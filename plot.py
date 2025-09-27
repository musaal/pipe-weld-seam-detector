import matplotlib.pyplot as plt
from helpers import EMA
# from icecream import ic 
import numpy as np
import torch
from joblib import load



def plot_loss(path_to_save, train=True):
    plt.rcParams.update({'font.size': 10})
    with open(path_to_save + "/train_loss.txt", 'r') as f:
        loss_list = [float(line) for line in f.readlines()]
    if train:
        title = "Train"
    else:
        title = "Validation"
    EMA_loss = EMA(loss_list)
    plt.plot(loss_list, label = "loss")
    plt.plot(EMA_loss, label="EMA loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.title(title+"_loss")
    plt.savefig(path_to_save+f"/{title}.png")
    plt.close()


# # Load scalers
# target_scaler = load('target_scaler.joblib')
# arr_scaler = load('arr_scaler.joblib')


def plot_training(batch_size , epoch, path_to_save_predictions, arr_unscaled, target_info_unscaled, pred__out, file_id, idx_):
    # print(arr_unscaled.shape)
    # print(target_info_unscaled.shape)
    # print(target_info_unscaled)
    # print(file_id)
    # print(idx_)
    
    arr_unscaled = arr_unscaled[0:1]
    file_id = file_id[0]
    idx_ = int(idx_[0])
    fig, axxes = plt.subplots(nrows=1,
                            ncols=1, figsize=(10,8), sharex=True, sharey=False)
    axxes = np.ravel(axxes)   
    for i, ax in enumerate(axxes):
        file = file_id
        arr_unscaled = arr_unscaled.squeeze(0)
        #arr_unscaled = arr_unscaled[:idx_,:]
        #print(target_info_unscaled.shape)
        target_info_unscaled = target_info_unscaled
        #datas, infos = unziplabelleddata(file)
        ax.imshow(arr_unscaled-np.median(arr_unscaled, axis=1, keepdims=True), aspect='auto', cmap='gray', vmin=-20, vmax=20, interpolation='none')
        for rec in target_info_unscaled:
            if 'Target' not in plt.gca().get_legend_handles_labels()[1]:
                ax.plot([rec[0], rec[1]], [rec[2], rec[3]], 
                        color='red', alpha=0.9, marker='o', linestyle='-', label='Target')
            else:
                ax.plot([rec[0], rec[1]], [rec[2], rec[3]], 
                        color='red', alpha=0.9, marker='o', linestyle='-')
        
        for rec in pred__out:
            if 'Target' not in plt.gca().get_legend_handles_labels()[1]:
                ax.plot([rec[0], rec[1]], [rec[2], rec[3]], 
                        color='b', alpha=0.9, marker='o', linestyle='-', label='Target')
            else:
                ax.plot([rec[0], rec[1]], [rec[2], rec[3]], 
                        color='b', alpha=0.9, marker='o', linestyle='-')
                
            

        ax.set_title(file, fontsize=6)
    fig.tight_layout()
    plt.savefig(path_to_save_predictions + f"/Epoch_{epoch}_Batch_{batch_size}.png")
    # plt.savefig(path_to_save_predictions+f"/Epoch_{str(epoch)}.png")
    plt.close() 



def plot_prediction(epoch, path_to_save_predictions, arr_unscaled, pred__out, file_id, idx_):

    # print(arr_unscaled.shape)
    # print(target_info_unscaled.shape)
    # print(target_info_unscaled)
    # print(file_id)
    # print(idx_)
    path_to_save_predictions = "save_out/"
    arr_unscaled = arr_unscaled[0:1]
    file_id = file_id[0]
    idx_ = int(idx_[0])
    fig, axxes = plt.subplots(nrows=1,
                            ncols=1, figsize=(10,8), sharex=True, sharey=False)
    axxes = np.ravel(axxes)   
    for i, ax in enumerate(axxes):
        file = file_id
        arr_unscaled = arr_unscaled.squeeze(0)
      
        ax.imshow(arr_unscaled-np.median(arr_unscaled, axis=1, keepdims=True), aspect='auto', cmap='gray', vmin=-20, vmax=20, interpolation='none')
        for rec in pred__out:
            if 'Target' not in plt.gca().get_legend_handles_labels()[1]:
                ax.plot([rec[0], rec[1]], [rec[2], rec[3]], 
                        color='b', alpha=0.9, marker='o', linestyle='-', label='Target')
            else:
                ax.plot([rec[0], rec[1]], [rec[2], rec[3]], 
                        color='b', alpha=0.9, marker='o', linestyle='-')
                
            

        ax.set_title(file, fontsize=6)
    fig.tight_layout()
    plt.savefig(path_to_save_predictions+f"/Epoch_{str(epoch)}.png")
    plt.close()

