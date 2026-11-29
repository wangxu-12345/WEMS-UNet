# WEMS-UNet
The running environment and steps are being organized.

1.Main Environments
  being organized.
2.Prepare the pre_trained weights
  being organized. 





  
3.Prepare the dataset
Synapse datasets
For the Synapse dataset, you could follow [Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet) to download the dataset, or you could download them from [Baidu](https://pan.baidu.com/share/init?surl=GMZE1KwODTnYLbsCspos9A&pwd=61w7).

After downloading the datasets, you are supposed to put them into './data/Synapse/', and the file format reference is as follows.

'./data/Synapse/'

                 lists

                       list_Synapse

                                    all.lst

                                    test_vol.txt

                                    train.txt

                  test_vol_h5

                             casexxxx.npy.h5
                  train_npz

                             casexxxx_slicexxx.npz
ISIC datasets
The ISIC17 and ISIC18 datasets, divided into a 7:3 ratio, can be found here.Baidu

After downloading the datasets, you are supposed to put them into './data/isic17/' and './data/isic18/', and the file format reference is as follows.

'./data/isic17/'

               train

                      images

                             .png
                       masks

                              .png
               val

                       images

                                .png
                        masks

                                .png
