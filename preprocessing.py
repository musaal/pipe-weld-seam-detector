import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from zipfile import ZipFile, BadZipFile
from scipy.stats import norm, wasserstein_distance, entropy

import torch
import torch.nn.functional as F



def unziplabelleddata(fn : str):
    '''
    import labelled data
    fn : file name
    returns
    dat : data array
    nfo : seam info
    '''
    with ZipFile(fn, 'r') as thezip:
        with thezip.open('data', mode='r') as thefile:
            dat = np.frombuffer(thefile.read(), dtype=np.float32).reshape((-1,5000))
        nfo = json.loads(thezip.read('info'))
        return dat, nfo
def unzipdata(fn : str):
    '''
    import unlabelled data
    fn : file name
    returns
    dat : data array
    '''
    with ZipFile(fn, 'r') as thezip:
        with thezip.open('data', mode='r') as thefile:
            dat = np.frombuffer(thefile.read(), dtype=np.float32).reshape((-1,5000))
        return dat
    
def categorize_wasserstein(value):
            if value <= 19:
                return 1
            elif 20 <= value <= 25:
                return 2
            elif 25 <= value <= 31:
                return 3
            elif 31 <= value <= 37:
                return 4
            elif 37 <= value <= 43:
                return 5
            elif 43 <= value <= 50:
                return 6
            else:
                return 7
    
remove_ids = [
    'fea77d41-1292-4b7e-9ca5-1149ba857e53',
    '660bc157-3812-4fba-9be3-819fa1c0c767',
    '2d9f76cc-b791-4f2e-92c4-0035f2350230',
    '306fb0c4-600f-4dd1-9944-ca3cae7c1106',
    'ef8f118d-c543-4cc8-b552-b45dc1552270',
    'f2ebf35b-3990-4bf2-a54f-849038c08001'
]


def periodic_pad(x, pad):
    # pad = (left, right, top, bottom)
    top = pad
    tail = x[-top:,:]
    #head = x[:bottom,:]  # vertical wrap

    return np.concatenate([tail,x],axis = 0)
        

        

class preprocessings:
    '''
    DataLoader class to load and manage data files
    '''

    def __init__(self,path : str):
        '''
        path : path to the directory containing data files
        '''

        self.path = path 
        self.files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
        self.files = [f for f in self.files if not any(rid in f for rid in remove_ids)]
        # print(len(self.files))

    def get_labelled_files(self):
        '''
        Get list of labelled data files
        returns
        labelled_files : list of labelled data file names
        '''
        labelled_files = []
        

        np.random.seed(42)
        perfect_carve = np.random.normal(125.18523, 3.8391402, 5000)# This generates different random arrays each time. If you want consistency, set a seed.
        wasserstein = []
        df_file = []
        target_len_array = 120
        target_len = 14
        defult_dict = {'start': 0, 'end': 0, 'orientstart': 0, 'orientend': 0}


        for i in range(len(self.files)):
            files = os.path.join(self.path, self.files[i])
            train_df, train_info = unziplabelleddata(files)
            mean_list = []


            mean_df = np.mean(train_df)
            std_df = np.std(train_df)
            # min_df = np.min(train_df)
            # max_df = np.max(train_df)
            df_len_value = len(train_df)
            raw ={
                'file': self.files[i].split('\\')[-1],
                'mean': mean_df,
                'std': std_df,

                # 'min': min_df,
                # 'max': max_df
                'length_df': df_len_value,
            }
            labelled_files.append(raw)

            for j in range(len(train_df)):
                wass = wasserstein_distance(
                    perfect_carve.astype(np.float32), train_df[j].astype(np.float32))


                mean_list.append(wass)


            mean = np.mean(mean_list)

            wasserstein.append(mean)


            while len(train_info) < target_len:
                train_info.append(defult_dict)

            target_len_array =120


            def BC_add(result_array,target_len_array =120):

                current_len = train_df.shape[0]


                rows_to_add = target_len_array - current_len
                result_array = train_df
                while current_len < target_len_array:
                    result_array = periodic_pad(result_array, pad=( current_len))
                    
                    current_len = result_array.shape[0]
                    if result_array.shape[0] >= target_len_array:
                        current_len = result_array.shape[0]
                        break
                result_array = result_array[:target_len_array,:]

                return result_array
            
            
            result_array = BC_add(train_df,target_len_array =120)

            raw = result_array-np.median(result_array, axis=1, keepdims=True) #result_array # ---> -wise centering  
            info_len = train_info

            df_info = {
                'file': self.files[i].split('\\')[-1],
                'length_df': raw,
                'length_info': info_len,
                
            }
            df_file.append(df_info)#'len_df': df_len_value, 


       

        df_summary = pd.DataFrame(labelled_files)
        df_summary['wasserstein'] = wasserstein
        df_summary['wasserstein'] = df_summary['wasserstein'].round().astype(int)
        df_summary['wasserstein_category'] = df_summary['wasserstein'].apply(categorize_wasserstein)
        
        df_summary = df_summary.sort_values(by='length_df', ascending=False)# this was to make the model learn from the easy to hard 
    
        # Combine df_file and df_summary into pairs (zip them together)
        paired_data = list(zip(df_file, df_summary.to_dict('records')))
        
        # Sort the paired data by the length_df from df_summary
        paired_data.sort(key=lambda x: x[1]['length_df'])  # Sorting based on the 'length_df' of the df_summary part
        
        # Unzip the paired data back into df_file and df_summary
        df_file_sorted, df_summary_sorted = zip(*paired_data)
        
        # Convert the sorted tuples back to lists of dictionaries and DataFrames
        df_file_sorted = list(df_file_sorted)
        df_summary_sorted = pd.DataFrame(df_summary_sorted)

        return df_file_sorted, df_summary_sorted


        # return df_file, df_summary
        


    def get_unlabelled_files(self):
        '''
        Get list of unlabelled data files
        returns
        labelled_files : list of labelled data file names
        '''
        labelled_files = []
        np.random.seed(42) 
        perfect_carve = np.random.normal(125.18523, 3.8391402, 5000)
        wasserstein = []
        df_file_test = []
        target_len_array = 120
        target_len = 14
        defult_dict = {'start': 0, 'end': 0, 'orientstart': 0, 'orientend': 0}

        for i in range(len(self.files)):
            files = os.path.join(self.path, self.files[i])
            test_df = unzipdata(files)
            mean_df = np.mean(test_df)
            std_df = np.std(test_df)
            


            df_len_value = len(test_df)
            raw ={
                'file': self.files[i].split('\\')[-1],
                'mean': mean_df,
                'std': std_df,

                # 'min': min_df,
                # 'max': max_df
                'length_df': df_len_value,
            }
            labelled_files.append(raw)



            mean_list = []


            for j in range(len(test_df)):
                wass = wasserstein_distance(
                    perfect_carve.astype(np.float32), test_df[j].astype(np.float32))


                mean_list.append(wass)


            mean = np.mean(mean_list)

            wasserstein.append(mean)

            def BC_add(result_array,target_len_array =120):

                current_len = test_df.shape[0]


                rows_to_add = target_len_array - current_len
                result_array = test_df
                while current_len < target_len_array:
                    result_array = periodic_pad(result_array, pad=( current_len))
                    
                    current_len = result_array.shape[0]
                    if result_array.shape[0] >= target_len_array:
                        current_len = result_array.shape[0]
                        break
                result_array = result_array[:target_len_array,:]

                return result_array
            
            
            result_array = BC_add(test_df,target_len_array =120)


            raw = result_array-np.median(result_array, axis=1, keepdims=True) #result_array ---> -wise centering  


            df_info = {
                'file': self.files[i].split('\\')[-1],
                'length_df': raw,
                #'len_df': df_len_value,

            }
            df_file_test.append(df_info)

            
        # df_file_test.sort(key=lambda x: x['len_df'], reverse=True)
        # for df_info_dict in df_file_test:
        #     if 'len_df' in df_info_dict:
        #         df_info_dict.pop('len_df')



            


        df_summary_test = pd.DataFrame(labelled_files)
        df_summary_test['wasserstein'] = wasserstein
        df_summary_test['wasserstein'] = df_summary_test['wasserstein'].round().astype(int)

        

        df_summary_test['wasserstein_category'] = df_summary_test['wasserstein'].apply(categorize_wasserstein)
        


        df_summary_test = df_summary_test.sort_values(by='length_df', ascending=False)
    
        
        # Combine df_file and df_summary into pairs (zip them together)
        paired_data = list(zip(df_file_test, df_summary_test.to_dict('records')))
        
        # Sort the paired data by the length_df from df_summary
        paired_data.sort(key=lambda x: x[1]['length_df'])  # Sorting based on the 'length_df' of the df_summary part
        
        # Unzip the paired data back into df_file and df_summary
        df_file_sorted, df_summary_sorted = zip(*paired_data)
        
        # Convert the sorted tuples back to lists of dictionaries and DataFrames
        df_file_sorted = list(df_file_sorted)
        df_summary_sorted = pd.DataFrame(df_summary_sorted)

        # print(df_summary_sorted.shape)
        # print(len(df_file_sorted))
        return df_file_sorted, df_summary_sorted


        # return df_summary_test, df_file_test

