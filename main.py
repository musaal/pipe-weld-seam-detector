from preprocessing import *
from DataLoaders import *   # you need to change the simple_test to  r'labelled' 
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from joblib import load
from traning_method import * # should be set off if you delete the joblib file to creat new one 
from inference import *      # should be set off if you delete the joblib file to creat new one 
from plot import *
from helpers import * 

import argparse


def main(
    data_path: r'simple_test',
    path_to_save_model = "save_model/",
    path_to_save_loss = "save_loss/", 
    path_to_save_predictions = "save_predictions/", 
    device = "cpu"
):
    clean_directory()
    # Load and preprocess data
    data_path = r'simple_test'         # only 250 file you can replce with r'labelled' 
    data_path_test = r'test_the_model' # only 5 file you can replce with r'unlabelled'
    data_file = "simple_test"          # only 250 file you can replce with r'labelled' 
    data_file_test ="test_the_model"   # only 5 file you can replce with r'unlabelled'
    batch_size = 10
    test_file = 5
    epoch  =100

    preprocess = preprocessings(data_path)
    df, df_1 = preprocess.get_labelled_files()

    #Create dataset and dataloader
    dataset = loading(df, df_1, data_name=data_file,is_train=True)
    
    train_loader = DataLoader(dataset, batch_size= batch_size, shuffle=True)



    
            
    preprocess_test = preprocessings(data_path_test)
    df_test, df_1_test = preprocess_test.get_unlabelled_files()

    # Create dataset and dataloader
    dataset_test = loading(df_test, df_1_test, data_name=data_file_test,is_train=False)
    test_loader = DataLoader(dataset_test, batch_size= test_file, shuffle=False)

    
    best_model = transformer(train_loader, 
                EPOCH = epoch ,
                path_to_save_model = path_to_save_model, 
                path_to_save_loss = path_to_save_loss , 
                path_to_save_predictions = path_to_save_predictions , 
                device = device
                ) #"best_train_19.pth"
    
    infra(f"best_train_{epoch-1}.pth",test_loader, test_file, path_to_save_predictions, path_to_save_model, device)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_to_save_model",type=str,default="save_model/")
    parser.add_argument("--path_to_save_loss",type=str,default="save_loss/")
    parser.add_argument("--path_to_save_predictions",type=str,default="save_predictions/")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()



    main(
        data_path='simple_test', 
        path_to_save_model="save_model/", 
        path_to_save_loss="save_loss/", 
        path_to_save_predictions="save_predictions/", 
        device="cuda" if torch.cuda.is_available() else "cpu"
    )



















