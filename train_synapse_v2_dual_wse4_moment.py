import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random
import numpy as np

import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

from datasets.dataset import RandomGenerator
from engine_synapse_moment import *
from geometry_supervision_wse4 import supervision_signature

from models.vmunet.vmunetv2_dual_encoder_wse4_moment import VMUNetV2 as VMUNetV2Dual

import sys
from utils_synapse_moment import *
from config_setting_synapse_v2_dual_wse4_moment import setting_config

import warnings
warnings.filterwarnings("ignore")


def _checkpoint_incompatible(model_state, checkpoint_state):
    missing = [k for k in model_state.keys() if k not in checkpoint_state]
    unexpected = [k for k in checkpoint_state.keys() if k not in model_state]
    mismatched = [
        k for k, v in checkpoint_state.items()
        if k in model_state and model_state[k].shape != v.shape
    ]
    return missing, unexpected, mismatched


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    try:
        import imgaug as ia
        ia.seed(worker_seed)
    except ImportError:
        pass


def main(config):
    if config.distributed:
        raise NotImplementedError("This entry supports one process only; set distributed=False.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the original Synapse train/evaluation pipeline.")
    signature = supervision_signature(config)
    if bool(config.deep_supervision) != (signature['mode'] != 'single'):
        raise ValueError("deep_supervision and supervision_mode disagree")
    if config.input_size_h % 32 or config.input_size_w % 32:
        raise ValueError("Input height and width must be divisible by 32")

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    curve_dir = os.path.join(config.work_dir, 'curves')
    curve_csv_path = os.path.join(curve_dir, 'training_curves.csv')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)
    if not os.path.exists(curve_dir):
        os.makedirs(curve_dir)

    global logger
    logger = get_logger('train', log_dir)
    log_config_info(config, logger)


    print('#----------GPU init----------#')
    set_seed(config.seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

    try:
        import imgaug as ia
        ia.seed(config.seed)
    except ImportError:
        pass

    gpu_ids = [0]
    torch.cuda.empty_cache()
    gpus_type, gpus_num = torch.cuda.get_device_name(), torch.cuda.device_count()
    if config.distributed:
        print('#----------Start DDP----------#')
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.manual_seed_all(config.seed)
        config.local_rank = torch.distributed.get_rank()


    print('#----------Preparing dataset----------#')
    train_dataset = config.datasets(
        base_dir=config.data_path,
        list_dir=config.list_dir,
        split="train",
        transform=transforms.Compose(
            [RandomGenerator(
                output_size=[config.input_size_h, config.input_size_w],
                num_classes=config.num_classes,
                strong_aug=True,
                normalize=True,
            )]
        )
    )

    train_tf = (
        train_dataset.transform.transforms[0]
        if hasattr(train_dataset.transform, "transforms")
        else train_dataset.transform
    )
    config.norm_x_transform = getattr(train_tf, "norm_x_transform", None)

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if config.distributed else None

    g = torch.Generator()
    g.manual_seed(config.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size // gpus_num if config.distributed else config.batch_size,
        shuffle=(train_sampler is None),
        pin_memory=True,
        num_workers=config.num_workers,
        sampler=train_sampler,
        persistent_workers=True if config.num_workers > 0 else False,
        prefetch_factor=4 if config.num_workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=g,
    )

    val_dataset = config.datasets(
        base_dir=config.volume_path,
        split="test_vol",
        list_dir=config.list_dir,
    )
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if config.distributed else None
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
        num_workers=config.num_workers,
        sampler=val_sampler,
        persistent_workers=True if config.num_workers > 0 else False,
        prefetch_factor=4 if config.num_workers > 0 else None,
    )


    print('#----------Prepareing Models----------#')
    model_cfg = config.model_config
    if config.network != 'vmunetv2_dual_wse4_moment':
        raise ValueError('Use the matching WSE4 moment configuration.')
    model = VMUNetV2Dual(**model_cfg)
    model.load_from()
    logger.info('supervision settings: %s', signature)
    logger.info('Validation/test use P1 only. Train total and validation loss are different objectives.')

    if config.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).cuda()
        model = DDP(model, device_ids=[config.local_rank], output_device=config.local_rank)
    else:
        model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])


    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler()


    print('#----------Set other params----------#')
    min_loss = 999
    min_epoch = 1
    best_dice = 0.0
    best_hd95 = 999.0
    best_epoch = 0
    second_best_dice = -1.0
    second_best_hd95 = 999.0
    second_best_epoch = 0
    top2_dice_tolerance = float(getattr(config, 'top2_dice_tolerance', 0.001))
    if top2_dice_tolerance < 0:
        raise ValueError('top2_dice_tolerance must be non-negative.')
    best_ckpt_path = os.path.join(checkpoint_dir, 'best.pth')
    second_best_ckpt_path = os.path.join(checkpoint_dir, 'second_best.pth')
    start_epoch = 1


    if config.only_test_and_save_figs:
        checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device('cpu'))
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            checkpoint = checkpoint['model_state_dict']
        missing, unexpected = model.module.load_state_dict(checkpoint, strict=False)
        if missing or unexpected:
            logger.info(
                f'partial test checkpoint load: missing={len(missing)}, unexpected={len(unexpected)}'
            )
        config.work_dir = config.img_save_path
        outputs = os.path.join(config.work_dir, 'outputs')
        if not os.path.exists(outputs):
            os.makedirs(outputs)
        mean_dice, mean_hd95 = test_one_epoch_final_eval(
            val_loader, model, 0, logger, config, test_save_path=outputs,
        )
        print(mean_dice, mean_hd95)
        return


    if os.path.exists(resume_model) and getattr(config, 'auto_resume', True):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        if checkpoint.get('supervision_signature') != signature:
            raise RuntimeError(
                'Resume refused: supervision version/mode/weights differ. '
                'Use a fresh VMUNET_RUN_DIR for a new ablation.'
            )
        ckpt_state = checkpoint['model_state_dict']
        model_state = model.module.state_dict()
        missing, unexpected, mismatched = _checkpoint_incompatible(model_state, ckpt_state)

        if missing or unexpected or mismatched:
            raise RuntimeError(
                'Resume checkpoint does not match this model; refusing to overwrite its run directory. '
                f'missing={missing[:5]}, unexpected={unexpected[:5]}, mismatched={mismatched[:5]}'
            )
        else:
            model.module.load_state_dict(ckpt_state)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if config.amp and checkpoint.get('scaler_state_dict'):
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            saved_epoch = checkpoint['epoch']
            start_epoch += saved_epoch

            min_loss = checkpoint.get('min_loss', min_loss)
            min_epoch = checkpoint.get('min_epoch', min_epoch)
            loss = checkpoint.get('loss', min_loss)
            best_dice = checkpoint.get('best_dice', best_dice)
            best_hd95 = checkpoint.get('best_hd95', best_hd95)
            best_epoch = checkpoint.get('best_epoch', best_epoch)
            second_best_dice = checkpoint.get('second_best_dice', second_best_dice)
            second_best_hd95 = checkpoint.get('second_best_hd95', second_best_hd95)
            second_best_epoch = checkpoint.get('second_best_epoch', second_best_epoch)

            log_info = (
                f'resuming model from {resume_model}. '
                f'resume_epoch: {saved_epoch}, '
                f'min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}, '
                f'best_dice: {best_dice:.4f}, best_hd95: {best_hd95:.4f}, best_epoch: {best_epoch}, '
                f'second_best_dice: {second_best_dice:.4f}, '
                f'second_best_epoch: {second_best_epoch}'
            )
            logger.info(log_info)
    elif os.path.exists(resume_model):
        logger.info(f'auto_resume is disabled, skip {resume_model}')

    ranking_repaired = False
    if start_epoch > 1:
        best_checkpoint_valid = (
            best_epoch > 0
            and np.isfinite(best_dice)
            and os.path.exists(best_ckpt_path)
        )
        second_checkpoint_valid = (
            second_best_epoch > 0
            and np.isfinite(second_best_dice)
            and os.path.exists(second_best_ckpt_path)
        )

        if not best_checkpoint_valid and second_checkpoint_valid:
            os.replace(second_best_ckpt_path, best_ckpt_path)
            best_dice = second_best_dice
            best_hd95 = second_best_hd95
            best_epoch = second_best_epoch
            second_best_dice = -1.0
            second_best_hd95 = 999.0
            second_best_epoch = 0
            ranking_repaired = True
            logger.warning(
                'rank-1 checkpoint was missing during resume; promoted the valid '
                'rank-2 checkpoint to rank 1'
            )
        elif not best_checkpoint_valid and (best_epoch > 0 or second_best_epoch > 0):
            best_dice = 0.0
            best_hd95 = 999.0
            best_epoch = 0
            second_best_dice = -1.0
            second_best_hd95 = 999.0
            second_best_epoch = 0
            ranking_repaired = True
            logger.warning(
                'top-2 checkpoint files were unavailable during resume; reset '
                'their ranking metadata'
            )
        elif best_checkpoint_valid and not second_checkpoint_valid and second_best_epoch > 0:
            second_best_dice = -1.0
            second_best_hd95 = 999.0
            second_best_epoch = 0
            ranking_repaired = True
            logger.warning(
                'rank-2 checkpoint was unavailable during resume; reset only '
                'the rank-2 metadata'
            )

        if ranking_repaired:
            checkpoint['best_dice'] = best_dice
            checkpoint['best_hd95'] = best_hd95
            checkpoint['best_epoch'] = best_epoch
            checkpoint['second_best_dice'] = second_best_dice
            checkpoint['second_best_hd95'] = second_best_hd95
            checkpoint['second_best_epoch'] = second_best_epoch
            checkpoint['top2_dice_tolerance'] = top2_dice_tolerance
            torch.save(checkpoint, resume_model)
            logger.info('saved repaired top-2 ranking metadata back to latest.pth')

    if start_epoch == 1 and os.path.exists(curve_csv_path):
        os.remove(curve_csv_path)


    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):
        train_sampler.set_epoch(epoch) if config.distributed else None

        loss = train_one_epoch(
            train_loader, model, criterion, optimizer, scheduler, epoch, logger, config, scaler=scaler
        )

        if loss < min_loss:
            min_loss = loss
            min_epoch = epoch

        mean_dice = None
        mean_hd95 = None
        val_loss = None

        if epoch % config.val_interval == 0:
            mean_dice, mean_hd95, val_loss = val_one_epoch(
                val_dataset, val_loader, model, epoch, logger, config,
                test_save_path=None, val_or_test=False, criterion=criterion,
            )

            is_new_best = False
            is_new_second = False
            if not np.isfinite(mean_dice):
                logger.warning(
                    f'skip checkpoint ranking at epoch {epoch} because '
                    f'mean_dice is not finite: {mean_dice}'
                )
            else:
                is_new_best = (
                    mean_dice > best_dice
                    or (mean_dice == best_dice and epoch > best_epoch)
                )
                is_new_second = (
                    mean_dice > second_best_dice
                    or (mean_dice == second_best_dice and epoch > second_best_epoch)
                )

            if is_new_best:
                if best_epoch > 0 and os.path.exists(best_ckpt_path):
                    os.replace(best_ckpt_path, second_best_ckpt_path)
                    second_best_dice = best_dice
                    second_best_hd95 = best_hd95
                    second_best_epoch = best_epoch
                elif best_epoch > 0:
                    logger.warning(
                        f'cannot move previous best checkpoint at epoch {best_epoch} '
                        f'to rank 2 because {best_ckpt_path} is missing'
                    )

                torch.save(model.module.state_dict(), best_ckpt_path)
                best_dice = mean_dice
                best_hd95 = mean_hd95
                best_epoch = epoch
                logger.info(
                    f'save rank-1 model at epoch {epoch}, mean_dice: {mean_dice:.6f}, '
                    f'val_loss: {val_loss:.4f}'
                    if val_loss is not None else
                    f'save rank-1 model at epoch {epoch}, mean_dice: {mean_dice:.6f}'
                )
            elif is_new_second:
                torch.save(model.module.state_dict(), second_best_ckpt_path)
                second_best_dice = mean_dice
                second_best_hd95 = mean_hd95
                second_best_epoch = epoch
                logger.info(
                    f'save rank-2 model at epoch {epoch}, mean_dice: {mean_dice:.6f}, '
                    f'val_loss: {val_loss:.4f}'
                    if val_loss is not None else
                    f'save rank-2 model at epoch {epoch}, mean_dice: {mean_dice:.6f}'
                )

        now_lr = optimizer.state_dict()['param_groups'][0]['lr']
        append_training_curve_row(
            curve_csv_path,
            epoch=epoch,
            train_loss=loss,
            val_loss=val_loss,
            val_mean_dice=mean_dice,
            lr=now_lr,
        )
        plot_training_curves(curve_csv_path, curve_dir)

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'best_dice': best_dice,
                'best_hd95': best_hd95,
                'best_epoch': best_epoch,
                'second_best_dice': second_best_dice,
                'second_best_hd95': second_best_hd95,
                'second_best_epoch': second_best_epoch,
                'top2_dice_tolerance': top2_dice_tolerance,
                'loss': loss,
                'val_loss': val_loss,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'supervision_signature': signature,
            },
            os.path.join(checkpoint_dir, 'latest.pth')
        )

    candidates = []
    if best_epoch > 0 and np.isfinite(best_dice) and os.path.exists(best_ckpt_path):
        candidates.append({
            'rank': 1,
            'path': best_ckpt_path,
            'epoch': best_epoch,
            'val_dice': best_dice,
        })
    if (
        second_best_epoch > 0
        and np.isfinite(second_best_dice)
        and os.path.exists(second_best_ckpt_path)
    ):
        candidates.append({
            'rank': 2,
            'path': second_best_ckpt_path,
            'epoch': second_best_epoch,
            'val_dice': second_best_dice,
        })

    if candidates:
        print('#----------Testing----------#')

        candidates_by_rank = sorted(candidates, key=lambda item: item['rank'])
        candidate_text = ', '.join(
            f"rank-{item['rank']}: epoch {item['epoch']}, "
            f"val_dice {item['val_dice']:.6f}"
            for item in candidates_by_rank
        )
        logger.info(f'top-2 checkpoint candidates: {candidate_text}')

        if len(candidates) == 2:
            dice_gap = abs(candidates[0]['val_dice'] - candidates[1]['val_dice'])
            if dice_gap <= top2_dice_tolerance + 1e-12:
                selected = max(candidates, key=lambda item: item['epoch'])
                selection_reason = (
                    f'val Dice gap {dice_gap * 100:.4f} points <= '
                    f'{top2_dice_tolerance * 100:.4f} points; prefer the later epoch'
                )
            else:
                selected = max(candidates, key=lambda item: item['val_dice'])
                selection_reason = (
                    f'val Dice gap {dice_gap * 100:.4f} points > '
                    f'{top2_dice_tolerance * 100:.4f} points; prefer the higher Dice'
                )
        else:
            selected = candidates[0]
            selection_reason = 'only one valid checkpoint is available'

        selected_epoch = selected['epoch']
        selected_val_dice = selected['val_dice']
        logger.info(
            f"select rank-{selected['rank']} checkpoint at epoch {selected_epoch}, "
            f'val_dice {selected_val_dice:.6f}: {selection_reason}'
        )

        selected_weight = torch.load(selected['path'], map_location=torch.device('cpu'))
        model.module.load_state_dict(selected_weight)
        mean_dice, mean_hd95 = test_one_epoch_final_eval(
            val_loader, model, selected_epoch, logger, config, test_save_path=outputs,
        )
        logger.info(
            f"final test used {selected['path']}; kept the fixed checkpoint "
            f'file(s) for resume and repeated evaluation'
        )
    else:
        logger.warning('no valid rank-1 or rank-2 checkpoint is available for final testing')


if __name__ == '__main__':
    config = setting_config
    main(config)
