import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms.functional as TF
import numpy as np
import os
import math
import random
import logging
import logging.handlers
from matplotlib import pyplot as plt

from scipy.ndimage import zoom
import SimpleITK as sitk
from medpy import metric
from sklearn.metrics import matthews_corrcoef


def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def get_logger(name, log_dir):
    '''
    Args:
        name(str): name of logger
        log_dir(str): path of log
    '''

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    info_name = os.path.join(log_dir, '{}.info.log'.format(name))
    info_handler = logging.handlers.TimedRotatingFileHandler(info_name,
                                                             when='D',
                                                             encoding='utf-8')
    info_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')

    info_handler.setFormatter(formatter)

    logger.addHandler(info_handler)

    return logger


def log_config_info(config, logger):
    config_dict = config.__dict__
    log_info = f'#----------Config info----------#'
    logger.info(log_info)
    for k, v in config_dict.items():
        if k[0] == '_':
            continue
        else:
            log_info = f'{k}: {v},'
            logger.info(log_info)



def get_optimizer(config, model):
    assert config.opt in ['Adadelta', 'Adagrad', 'Adam', 'AdamW', 'Adamax', 'ASGD', 'RMSprop', 'Rprop', 'SGD'], 'Unsupported optimizer!'

    if config.opt == 'Adadelta':
        return torch.optim.Adadelta(
            model.parameters(),
            lr = config.lr,
            rho = config.rho,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Adagrad':
        return torch.optim.Adagrad(
            model.parameters(),
            lr = config.lr,
            lr_decay = config.lr_decay,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Adam':
        return torch.optim.Adam(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay,
            amsgrad = config.amsgrad
        )
    elif config.opt == 'AdamW':
        return torch.optim.AdamW(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay,
            amsgrad = config.amsgrad
        )
    elif config.opt == 'Adamax':
        return torch.optim.Adamax(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'ASGD':
        return torch.optim.ASGD(
            model.parameters(),
            lr = config.lr,
            lambd = config.lambd,
            alpha  = config.alpha,
            t0 = config.t0,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'RMSprop':
        return torch.optim.RMSprop(
            model.parameters(),
            lr = config.lr,
            momentum = config.momentum,
            alpha = config.alpha,
            eps = config.eps,
            centered = config.centered,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Rprop':
        return torch.optim.Rprop(
            model.parameters(),
            lr = config.lr,
            etas = config.etas,
            step_sizes = config.step_sizes,
        )
    elif config.opt == 'SGD':
        return torch.optim.SGD(
            model.parameters(),
            lr = config.lr,
            momentum = config.momentum,
            weight_decay = config.weight_decay,
            dampening = config.dampening,
            nesterov = config.nesterov
        )
    else:
        return torch.optim.SGD(
            model.parameters(),
            lr = 0.01,
            momentum = 0.9,
            weight_decay = 0.05,
        )


def get_scheduler(config, optimizer):
    assert config.sch in ['StepLR', 'MultiStepLR', 'ExponentialLR', 'CosineAnnealingLR', 'ReduceLROnPlateau',
                        'CosineAnnealingWarmRestarts', 'WP_MultiStepLR', 'WP_CosineLR'], 'Unsupported scheduler!'
    if config.sch == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size = config.step_size,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'MultiStepLR':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones = config.milestones,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'ExponentialLR':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max = config.T_max,
            eta_min = config.eta_min,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode = config.mode, 
            factor = config.factor, 
            patience = config.patience, 
            threshold = config.threshold, 
            threshold_mode = config.threshold_mode, 
            cooldown = config.cooldown, 
            min_lr = config.min_lr, 
            eps = config.eps
        )
    elif config.sch == 'CosineAnnealingWarmRestarts':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0 = config.T_0,
            T_mult = config.T_mult,
            eta_min = config.eta_min,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'WP_MultiStepLR':
        lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else config.gamma**len(
                [m for m in config.milestones if m <= epoch])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)
    elif config.sch == 'WP_CosineLR':
        lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else 0.5 * (
                math.cos((epoch - config.warm_up_epochs) / (config.epochs - config.warm_up_epochs) * math.pi) + 1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)

    return scheduler



def save_imgs(img, msk, msk_pred, i, save_path, datasets, threshold=0.5, test_data_name=None):
    img = img.squeeze(0).permute(1,2,0).detach().cpu().numpy()
    img = img / 255. if img.max() > 1.1 else img
    
    if datasets == 'retinal':
        msk = np.squeeze(msk, axis=0)
        msk_pred = np.squeeze(msk_pred, axis=0)
    else:
        att_msk = np.squeeze(msk_pred, axis=0)
        msk = np.where(np.squeeze(msk, axis=0) > 0.5, 1, 0)
        msk_pred = np.where(np.squeeze(msk_pred, axis=0) > threshold, 1, 0)

    plt.figure(figsize=(10, 20))

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.05, hspace=0.05)

    plt.subplot(4, 1, 1)
    plt.imshow(img)
    plt.axis('off')
    plt.title('Original Image')

    plt.subplot(4, 1, 2)
    plt.imshow(msk, cmap='gray')
    plt.axis('off')
    plt.title('Ground Truth Mask')

    plt.subplot(4, 1, 3)
    plt.imshow(msk_pred, cmap='gray')
    plt.axis('off')
    plt.title('Predicted Mask')

    plt.subplot(4, 1, 4)
    plt.imshow(img)
    plt.imshow(att_msk, cmap='jet', alpha=0.5)
    plt.axis('off')
    plt.title('Attention Map Overlay')

    if test_data_name is not None:
        save_path = save_path + test_data_name + '_'
    plt.savefig(save_path + str(i) + '.png', bbox_inches='tight', pad_inches=0)
    plt.close()
    


class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)

        return self.bceloss(pred_, target_)


class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, pred, target):
        smooth = 1
        size = pred.size(0)

        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        intersection = pred_ * target_
        dice_score = (2 * intersection.sum(1) + smooth)/(pred_.sum(1) + target_.sum(1) + smooth)
        dice_loss = 1 - dice_score.sum()/size

        return dice_loss
    

class nDiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(nDiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


class CeDiceLoss(nn.Module):
    def __init__(self, num_classes, loss_weight=[0.4, 0.6]):
        super(CeDiceLoss, self).__init__()
        self.celoss = nn.CrossEntropyLoss()
        self.diceloss = nDiceLoss(num_classes)
        self.loss_weight = loss_weight
    
    def forward(self, pred, target):
        loss_ce = self.celoss(pred, target[:].long())
        loss_dice = self.diceloss(pred, target, softmax=True)
        loss = self.loss_weight[0] * loss_ce + self.loss_weight[1] * loss_dice
        return loss


class BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(BceDiceLoss, self).__init__()
        self.bce = BCELoss()
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        bceloss = self.bce(pred, target)
        diceloss = self.dice(pred, target)

        loss = self.wd * diceloss + self.wb * bceloss
        return loss
    

class GT_BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(GT_BceDiceLoss, self).__init__()
        self.bcedice = BceDiceLoss(wb, wd)

    def forward(self, gt_pre, out, target):
        bcediceloss = self.bcedice(out, target)
        gt_pre5, gt_pre4, gt_pre3, gt_pre2, gt_pre1 = gt_pre
        gt_loss = self.bcedice(gt_pre5, target) * 0.1 + self.bcedice(gt_pre4, target) * 0.2 + self.bcedice(gt_pre3, target) * 0.3 + self.bcedice(gt_pre2, target) * 0.4 + self.bcedice(gt_pre1, target) * 0.5
        return bcediceloss + gt_loss



class myToTensor:
    def __init__(self):
        pass
    def __call__(self, data):
        image, mask = data
        return torch.tensor(image).permute(2,0,1), torch.tensor(mask).permute(2,0,1)
       

class myResize:
    def __init__(self, size_h=256, size_w=256):
        self.size_h = size_h
        self.size_w = size_w
    def __call__(self, data):
        image, mask = data
        return TF.resize(image, [self.size_h, self.size_w]), TF.resize(mask, [self.size_h, self.size_w])
       

class myRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p: return TF.hflip(image), TF.hflip(mask)
        else: return image, mask
            

class myRandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p: return TF.vflip(image), TF.vflip(mask)
        else: return image, mask


class myRandomRotation:
    def __init__(self, p=0.5, degree=[0,360]):
        self.angle = random.uniform(degree[0], degree[1])
        self.p = p
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p: return TF.rotate(image,self.angle), TF.rotate(mask,self.angle)
        else: return image, mask 


class myNormalize:
    def __init__(self, data_name, train=True):
        if data_name == 'isic18':
            if train:
                self.mean = 157.561
                self.std = 26.706
            else:
                self.mean = 149.034
                self.std = 32.022
        elif data_name == 'isic17':
            if train:
                self.mean = 159.922
                self.std = 28.871
            else:
                self.mean = 148.429
                self.std = 25.748
        elif data_name == 'isic18_82':
            if train:
                self.mean = 156.2899
                self.std = 26.5457
            else:
                self.mean = 149.8485
                self.std = 35.3346
            
    def __call__(self, data):
        img, msk = data
        img_normalized = (img-self.mean)/self.std
        img_normalized = ((img_normalized - np.min(img_normalized)) 
                            / (np.max(img_normalized)-np.min(img_normalized))) * 255.
        return img_normalized, msk
    


from thop import profile
def cal_params_flops(model, size, logger):
    input = torch.randn(1, 3, size, size).cuda()
    flops, params = profile(model, inputs=(input,))
    print('flops',flops/1e9)
    print('params',params/1e6)

    total = sum(p.numel() for p in model.parameters())
    print("Total params: %.2fM" % (total/1e6))
    logger.info(f'flops: {flops/1e9}, params: {params/1e6}, Total params: : {total/1e6:.4f}')






FINAL_EVAL_METRICS = ("dc", "hd95", "jc", "asd", "se", "sp", "pr")


def pretty_number_final_eval(number, metric_name):
    """Format metrics for final evaluation: overlap metrics as %, distance metrics as raw values."""
    if any(e in metric_name for e in ("hd", "asd")):
        return round(float(number), 2)
    return round(float(number) * 100, 2)


def save_json_final_eval(obj, path):
    """Save final-evaluation testing metrics to json."""
    import json
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=4)


def append_training_curve_row(csv_path, epoch, train_loss, val_loss=None, val_mean_dice=None, lr=None):
    """Append one epoch of training/validation metrics to a CSV file."""
    import csv

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = ["epoch", "train_loss", "val_loss", "val_mean_dice", "lr"]
    write_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0

    row = {
        "epoch": int(epoch),
        "train_loss": float(train_loss) if train_loss is not None else "",
        "val_loss": float(val_loss) if val_loss is not None else "",
        "val_mean_dice": float(val_mean_dice) if val_mean_dice is not None else "",
        "lr": float(lr) if lr is not None else "",
    }

    with open(csv_path, "a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _read_training_curve_csv(csv_path):
    """Read training curve CSV and return numeric lists, skipping blank validation fields."""
    import csv

    rows = []
    if not os.path.exists(csv_path):
        return rows

    def _to_float(value):
        if value in (None, ""):
            return None
        try:
            return float(value)
        except ValueError:
            return None

    with open(csv_path, "r", newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rows.append({
                "epoch": int(float(row["epoch"])),
                "train_loss": _to_float(row.get("train_loss")),
                "val_loss": _to_float(row.get("val_loss")),
                "val_mean_dice": _to_float(row.get("val_mean_dice")),
                "lr": _to_float(row.get("lr")),
            })
    return rows


def plot_training_curves(csv_path, save_dir):
    """Plot train/val loss, val Dice, learning rate, and an overfit-check figure."""
    rows = _read_training_curve_csv(csv_path)
    if len(rows) == 0:
        return

    os.makedirs(save_dir, exist_ok=True)

    epochs = [r["epoch"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_epochs = [r["epoch"] for r in rows if r["val_loss"] is not None]
    val_loss = [r["val_loss"] for r in rows if r["val_loss"] is not None]
    dice_epochs = [r["epoch"] for r in rows if r["val_mean_dice"] is not None]
    val_dice = [r["val_mean_dice"] for r in rows if r["val_mean_dice"] is not None]
    lr_epochs = [r["epoch"] for r in rows if r["lr"] is not None]
    lr_values = [r["lr"] for r in rows if r["lr"] is not None]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="train loss")
    if len(val_loss) > 0:
        plt.plot(val_epochs, val_loss, marker="o", label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train / Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"), dpi=200)
    plt.close()

    if len(val_dice) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(dice_epochs, val_dice, marker="o", label="val mean Dice")
        plt.xlabel("Epoch")
        plt.ylabel("Mean Dice")
        plt.title("Validation Mean Dice")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "val_dice_curve.png"), dpi=200)
        plt.close()

    if len(lr_values) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(lr_epochs, lr_values, label="learning rate")
        plt.xlabel("Epoch")
        plt.ylabel("LR")
        plt.title("Learning Rate")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "lr_curve.png"), dpi=200)
        plt.close()

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(epochs, train_loss, label="train loss")
    if len(val_loss) > 0:
        ax1.plot(val_epochs, val_loss, marker="o", label="val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)

    lines, labels = ax1.get_legend_handles_labels()
    if len(val_dice) > 0:
        ax2 = ax1.twinx()
        ax2.plot(dice_epochs, val_dice, marker="s", linestyle="--", label="val mean Dice")
        ax2.set_ylabel("Mean Dice")
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines += lines2
        labels += labels2

    ax1.legend(lines, labels, loc="best")
    plt.title("Overfitting Check")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "overfit_check_curve.png"), dpi=200)
    plt.close(fig)


def calculate_metric_percase(pred, gt, compute_hd95=True):
    """
    Calculate Dice and optional HD95 for one class.

    [MODIFIED] compute_hd95=False is used during training validation to make validation fast.
    HD95 is expensive on 3D volumes, so it is only computed during final testing.
    """
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt) if compute_hd95 else 0.0
        return dice, hd95
    elif pred.sum() > 0 and gt.sum() == 0:
        return 1, 0
    else:
        return 0, 0


def calculate_metric_perclass_final_eval(pred, gt):
    """
    Full metrics for final evaluation.
    Returns: dc, hd95, jc, asd, se, sp, pr.
    """
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        jaccard = metric.binary.jc(pred, gt)
        asd = metric.binary.assd(pred, gt)
        se = metric.binary.sensitivity(pred, gt)
        sp = metric.binary.specificity(pred, gt)
        pr = metric.binary.precision(pred, gt)
        return dice, hd95, jaccard, asd, se, sp, pr
    elif pred.sum() > 0 and gt.sum() == 0:
        return 1, 0, 1, 0, 1, 1, 1
    else:
        return 0, 0, 0, 0, 1, 1, 1


def _predict_volume_slice_by_slice(image, net, patch_size, norm_x_transform=None):
    """
    Shared slice-by-slice inference used by fast validation and full testing.
    Input image is a numpy array with shape [D, H, W] or [H, W].
    """
    net.eval()
    if len(image.shape) == 3:
        prediction = np.zeros_like(image, dtype=np.uint8)
        for ind in range(image.shape[0]):
            image_slice = image[ind, :, :]
            x, y = image_slice.shape[0], image_slice.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                image_slice = zoom(image_slice, (patch_size[0] / x, patch_size[1] / y), order=3)

            if norm_x_transform is not None:
                input_tensor = norm_x_transform(image_slice).unsqueeze(0).float().cuda()
            else:
                input_tensor = torch.from_numpy(image_slice).unsqueeze(0).unsqueeze(0).float().cuda()

            with torch.no_grad():
                outputs = net(input_tensor)
                if isinstance(outputs, (list, tuple)):
                    outputs = outputs[0]
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                prediction[ind] = pred.astype(np.uint8)
    else:
        if norm_x_transform is not None:
            input_tensor = norm_x_transform(image).unsqueeze(0).float().cuda()
        else:
            input_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
        with torch.no_grad():
            outputs = net(input_tensor)
            if isinstance(outputs, (list, tuple)):
                outputs = outputs[0]
            out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy().astype(np.uint8)
    return prediction


def _make_input_tensor_from_slice(image_slice, norm_x_transform=None):
    """Build a CUDA tensor with shape [1, C, H, W] from a 2D validation slice."""
    if norm_x_transform is not None:
        input_tensor = norm_x_transform(image_slice)
        if input_tensor.dim() == 2:
            input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.unsqueeze(0).float().cuda()
    else:
        input_tensor = torch.from_numpy(image_slice).unsqueeze(0).unsqueeze(0).float().cuda()
    return input_tensor


def _predict_and_loss_volume_slice_by_slice(image, label, net, patch_size, criterion, norm_x_transform=None):
    """
    Slice-by-slice validation that reuses the same forward pass for prediction and val_loss.

    This is used only during training validation. It keeps Dice validation consistent with
    test_single_volume while also returning an average criterion loss over slices.
    """
    net.eval()
    loss_list = []

    if len(image.shape) == 3:
        prediction = np.zeros_like(image, dtype=np.uint8)
        for ind in range(image.shape[0]):
            image_slice = image[ind, :, :]
            label_slice = label[ind, :, :]
            x, y = image_slice.shape[0], image_slice.shape[1]

            if x != patch_size[0] or y != patch_size[1]:
                image_patch = zoom(image_slice, (patch_size[0] / x, patch_size[1] / y), order=3)
                label_patch = zoom(label_slice, (patch_size[0] / x, patch_size[1] / y), order=0)
            else:
                image_patch = image_slice
                label_patch = label_slice

            input_tensor = _make_input_tensor_from_slice(image_patch, norm_x_transform=norm_x_transform)
            target_tensor = torch.from_numpy(label_patch).unsqueeze(0).long().cuda()

            outputs = net(input_tensor)
            if isinstance(outputs, (list, tuple)):
                outputs = outputs[0]

            loss = criterion(outputs, target_tensor)
            loss_list.append(float(loss.item()))

            out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            if x != patch_size[0] or y != patch_size[1]:
                pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            else:
                pred = out
            prediction[ind] = pred.astype(np.uint8)
    else:
        image_slice = image
        label_slice = label
        x, y = image_slice.shape[0], image_slice.shape[1]
        if x != patch_size[0] or y != patch_size[1]:
            image_patch = zoom(image_slice, (patch_size[0] / x, patch_size[1] / y), order=3)
            label_patch = zoom(label_slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        else:
            image_patch = image_slice
            label_patch = label_slice

        input_tensor = _make_input_tensor_from_slice(image_patch, norm_x_transform=norm_x_transform)
        target_tensor = torch.from_numpy(label_patch).unsqueeze(0).long().cuda()

        outputs = net(input_tensor)
        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]

        loss = criterion(outputs, target_tensor)
        loss_list.append(float(loss.item()))

        out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
        out = out.cpu().detach().numpy()
        if x != patch_size[0] or y != patch_size[1]:
            prediction = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0).astype(np.uint8)
        else:
            prediction = out.astype(np.uint8)

    mean_loss = float(np.mean(loss_list)) if len(loss_list) > 0 else 0.0
    return prediction, mean_loss


def _save_nifti_outputs(image, label, prediction, test_save_path, case, z_spacing):
    """Save NIfTI files for final testing only."""
    os.makedirs(test_save_path, exist_ok=True)
    img_itk = sitk.GetImageFromArray(image.astype(np.float32))
    prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
    lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
    img_itk.SetSpacing((1, 1, z_spacing))
    prd_itk.SetSpacing((1, 1, z_spacing))
    lab_itk.SetSpacing((1, 1, z_spacing))
    sitk.WriteImage(prd_itk, os.path.join(test_save_path, case + "_pred.nii.gz"))
    sitk.WriteImage(img_itk, os.path.join(test_save_path, case + "_img.nii.gz"))
    sitk.WriteImage(lab_itk, os.path.join(test_save_path, case + "_gt.nii.gz"))


def _normalize_to_uint8(image_slice):
    image_slice = image_slice.astype(np.float32)
    image_slice = image_slice - image_slice.min()
    image_slice = image_slice / (image_slice.max() + 1e-8)
    return (image_slice * 255).astype(np.uint8)


def _colorize_mask(mask, classes):
    """Convert a label mask to RGB for PNG visualization."""
    palette = np.array([
        [0, 0, 0],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [255, 0, 255],
        [0, 255, 255],
        [255, 128, 0],
        [128, 0, 255],
        [0, 128, 255],
        [128, 255, 0],
        [255, 0, 128],
    ], dtype=np.uint8)
    if classes > len(palette):
        extra = np.random.default_rng(42).integers(0, 255, size=(classes - len(palette), 3), dtype=np.uint8)
        palette = np.concatenate([palette, extra], axis=0)
    safe_mask = np.clip(mask.astype(np.int64), 0, len(palette) - 1)
    return palette[safe_mask]


def save_case_pngs_final_eval(image, label, prediction, save_dir, case, classes, max_slices=8):
    """
    Save PNG visualization for final testing.

    [MODIFIED] PNG visualization only:
    - smooths rendered mask boundaries for display;
    - never modifies the original prediction array;
    - does not affect Dice/HD95/JC/ASD/SE/SP/PR/MCC or NIfTI outputs.
    """
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    os.makedirs(save_dir, exist_ok=True)

    vis_scale = 4

    def render_mask_for_png(mask, smooth_sigma=0.0):
        """Render a copied label mask with sub-pixel anti-aliasing."""
        mask_copy = mask.astype(np.int64, copy=True)
        height, width = mask_copy.shape
        large_size = (width * vis_scale, height * vis_scale)

        class_scores = []
        for class_id in range(classes):
            binary = (mask_copy == class_id)

            if not np.any(binary):
                class_scores.append(
                    np.full((large_size[1], large_size[0]),
                            -1e6, dtype=np.float32)
                )
                continue

            score = (
                distance_transform_edt(binary)
                - distance_transform_edt(~binary)
            ).astype(np.float32)

            if smooth_sigma > 0:
                score = gaussian_filter(
                    score, sigma=smooth_sigma, mode='nearest'
                )

            score_large = Image.fromarray(score, mode='F').resize(
                large_size, Image.Resampling.BICUBIC
            )
            class_scores.append(np.asarray(score_large, dtype=np.float32))

        label_large = np.argmax(np.stack(class_scores, axis=0), axis=0)
        rgb_large = _colorize_mask(label_large, classes)

        return np.asarray(
            Image.fromarray(rgb_large).resize(
                (width, height), Image.Resampling.LANCZOS
            )
        )

    if image.ndim == 2:
        image = image[None]
        label = label[None]
        prediction = prediction[None]

    depth = image.shape[0]
    fg_per_slice = label.reshape(depth, -1).sum(axis=1)
    valid_slices = np.where(fg_per_slice > 0)[0]

    if len(valid_slices) == 0:
        slice_ids = np.linspace(
            0, depth - 1, min(max_slices, depth)
        ).astype(int)
    elif len(valid_slices) > max_slices:
        ids = np.linspace(
            0, len(valid_slices) - 1, max_slices
        ).astype(int)
        slice_ids = valid_slices[ids]
    else:
        slice_ids = valid_slices

    for z in slice_ids:
        gray = _normalize_to_uint8(image[z])
        gray_rgb = np.stack([gray, gray, gray], axis=-1)

        gt_rgb = render_mask_for_png(label[z], smooth_sigma=0.0)

        prediction_vis = prediction[z].copy()
        pred_rgb = render_mask_for_png(
            prediction_vis, smooth_sigma=1.25
        )

        canvas = np.concatenate(
            [gray_rgb, gt_rgb, pred_rgb], axis=1
        )
        plt.imsave(
            os.path.join(save_dir, f"{case}_slice{int(z):03d}.png"),
            canvas
        )


def test_single_volume(image, label, net, classes, patch_size=[256, 256],
                    test_save_path=None, case=None, z_spacing=1, val_or_test=False,
                    norm_x_transform=None, criterion=None, return_loss=False):
    """
    Fast validation / legacy test entry.

    [MODIFIED] When val_or_test=False, only Dice is computed and HD95 is skipped.
    [MODIFIED] When criterion is provided and return_loss=True, also returns val_loss.
    This makes training-time validation fast by skipping expensive HD95 computation.
    """
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()

    need_loss = bool(return_loss and criterion is not None)
    if need_loss:
        prediction, mean_loss = _predict_and_loss_volume_slice_by_slice(
            image, label, net, patch_size, criterion, norm_x_transform=norm_x_transform
        )
    else:
        prediction = _predict_volume_slice_by_slice(image, net, patch_size, norm_x_transform=norm_x_transform)
        mean_loss = None

    metric_list = []
    compute_hd95 = bool(val_or_test)
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i, compute_hd95=compute_hd95))

    if test_save_path is not None and val_or_test is True:
        _save_nifti_outputs(image, label, prediction, test_save_path, case, z_spacing)

    if need_loss:
        return metric_list, mean_loss
    return metric_list


def test_single_volume_final_eval(image, label, net, classes, patch_size=[256, 256],
                                test_save_path=None, save_png_dir=None, case=None,
                                z_spacing=1, norm_x_transform=None):
    """
    Full final evaluation for one case.

    Returns:
        metrics: list with shape [classes - 1, len(FINAL_EVAL_METRICS)]
        mcc: Matthews correlation coefficient over foreground voxels
    """
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = _predict_volume_slice_by_slice(image, net, patch_size, norm_x_transform=norm_x_transform)

    metrics = []
    for i in range(1, classes):
        metrics.append(calculate_metric_perclass_final_eval(prediction == i, label == i))

    no_bg = label > 0
    if no_bg.sum() > 0:
        mcc = matthews_corrcoef(
            y_true=label[no_bg].reshape(-1),
            y_pred=prediction[no_bg].reshape(-1),
        )
    else:
        mcc = 0.0

    if test_save_path is not None:
        _save_nifti_outputs(image, label, prediction, test_save_path, case, z_spacing)

    if save_png_dir is not None:
        save_case_pngs_final_eval(image, label, prediction, save_png_dir, case, classes, max_slices=8)

    return metrics, float(mcc)
