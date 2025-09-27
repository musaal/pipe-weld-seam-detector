import numpy as np 
import torch
import torch.nn as nn
import torch.optim as optim
from helpers import *  
from plot import *
import logging
from model import Transformer # Assuming your model is in model.py
# from your_dataset_file import train_loader # Make sure you import your dataloader
train_loader_ = 0 

train_scaler = load('arr_scaler.joblib')
target_scaler = load('target_scaler.joblib')
def load_model(model, model_path, optimizer=None):
    # Load model weights
    model.load_state_dict(torch.load(model_path))
    model.eval()  # Set the model to evaluation mode
    return model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s", datefmt="[%Y-%m-%d %H:%M:%S]")
logger = logging.getLogger(__name__)

# print("Stats shape:", stats.shape)  Stats shape: torch.Size([4, 4])
#         #print("Stats values:", stats)
#         print('-----------------------------------')
#         print("Arr shape:", arr.shape)  Arr shape: torch.Size([4, 120, 5000])
#         #print(arr)
#         print('-----------------------------------')
#         print("Arr shape:", target_info_scaled.shape) Arr shape: torch.Size([4, 14, 4])
        #print(target_info_scaled)

def infra(best_model,train_loader, EPOCHS, path_to_save_predictions, path_to_save_model, device):


    NUM_HEADS = 8
    NUM_LAYERS = 4
    LEARNING_RATE = 1e-4
    EPOCH = EPOCHS # Increased for more meaningful training
    threshold = 0.0001
    patience = 5

    # 1. Define device and hyperparameters
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(os.path.join(path_to_save_model, model))  # Correct way

    model = Transformer(input_dim = 160 , model_dim = 160 , num_heads=NUM_HEADS, num_layers=NUM_LAYERS).double().to(device)
    # print(model)
    # print(path_to_save_model)
    model.load_state_dict(torch.load(path_to_save_model+best_model))
    criterion = torch.nn.MSELoss()

    val_loss = 0
    predictions = []
    targets = []
    with torch.no_grad():

        model.eval()
        model = model.float()
        print("Starting testing...")
        for epoch in range(EPOCH):
            epoch_loss = 0
            #i = epoch
            
            for batch_size, (stats_, arr_ , file_id , idx_) in enumerate(train_loader):
                
                for i in range(arr_.size(0)):
                    #print(stats.shape)
                    stats = stats_[i:i+1,:] 
                    # print(arr.shape)
                    arr = arr_[i:i+1,:,:]  
                    # print(arr.shape)



                    stats, arr,  = stats.to(device), arr.to(device)


                    # print(arr.shape)
                    # print(stats.shape)
                    # 4. Forward pass (make sure your forward method is `forward(self, src, stats)`)
                    pred = model(arr, stats, device)
                    #pred = pred[j:j+1,:,:] 




                    pred_list = pred.detach().cpu().numpy()
                    pred_list_loss = pred_list.reshape(-1, 4)

                    
                    arrscaled_np = arr.cpu().numpy()


                    arrunscaled_flat = train_scaler.inverse_transform(arrscaled_np.reshape(-1, 1))
                    arrunscaled = arrunscaled_flat.reshape(arrscaled_np.shape)

                    #print(pred_list_loss.shape)
                    pred__out = target_scaler.inverse_transform(pred_list_loss)
                    
                    
                    plot_prediction(epoch, path_to_save_predictions, arrunscaled, pred__out, file_id, idx_)

                
            

















