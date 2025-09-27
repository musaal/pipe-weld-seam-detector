import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler , MinMaxScaler
import torch
import numpy as np
from joblib import dump,load


def dictlist_to_array(dictlist, num_segments=14):
    arr = np.zeros((num_segments, 4), dtype=np.float32)
    for i, d in enumerate(dictlist[:num_segments]):
        arr[i] = [d['start'], d['end'], d['orientstart'], d['orientend']]
    return arr


class loading(Dataset):
    def __init__(self, df_file, df_summary, data_name, num_segments=14,is_train=True):
        self.df_file = df_file
        self.df_arrays = {item["file"]: item["length_df"] for item in df_file}
        self.df_summary = df_summary.sort_values(by=['length_df']) # for small to large data set 
        self.df_summary = df_summary.set_index("file")
        self.data_name = data_name
        self.num_segments = num_segments
        self.sensor_type = self.df_summary['length_df'].iloc[0]


        # files that exist in both sources
        self.files = list(self.df_summary.index) #list(set(self.df_summary.index))# list(set(self.df_summary.index))# & set(self.df_arrays.keys()))

        # normalize summary stats (mean, std, length_df, wasserstein_category)
        self.stats_cols = ["mean", "std", "length_df", "wasserstein_category"]
        # self.df_summary[self.stats_cols] = (
        #     self.df_summary[self.stats_cols] - self.df_summary[self.stats_cols].mean()
        # ) / self.df_summary[self.stats_cols].std()

        

        if is_train:
            # --- Training mode: fit & save scalers ---
            self.arr_scaler = MinMaxScaler()
            self.stats_scaler = StandardScaler()
            self.target_scaler = MinMaxScaler()

            all_arrs, all_stats, all_target_info = [], [], []

            for f in self.files:
                arr = self.df_arrays[f].astype(np.float32)
                all_arrs.append(arr.flatten())

                stats = self.df_summary.loc[f, self.stats_cols].values.astype(np.float32)
                all_stats.append(stats)

                if self.data_name == "simple_test":
                    self.df_arrays_info = {item["file"]: item["length_info"] for item in df_file}
                    target_info = dictlist_to_array(self.df_arrays_info[f], self.num_segments)
                    all_target_info.append(target_info)

            # Fit scalers
            self.arr_scaler.fit(np.concatenate(all_arrs).reshape(-1, 1))
            self.stats_scaler.fit(np.array(all_stats))
            if all_target_info:
                self.target_scaler.fit(np.vstack(all_target_info))

            # Save fitted scalers
            dump(self.arr_scaler, 'arr_scaler.joblib')
            dump(self.stats_scaler, 'stats_scaler.joblib')
            dump(self.target_scaler, 'target_scaler.joblib')

        else:
            # --- Inference mode: just load scalers ---
            self.arr_scaler = load('arr_scaler.joblib')
            self.stats_scaler = load('stats_scaler.joblib')
            self.target_scaler = load('target_scaler.joblib')

    def __len__(self):
        return len(self.files)

    

    def __getitem__(self, idx):

        sensor_type = self.sensor_type 
        

        file_id = self.files[idx]

        # Stats vector (before scaling)
        stats = self.df_summary.loc[file_id, self.stats_cols].values.astype(np.float32)

        # Original data: (num_segments, 4)
        arr = self.df_arrays[file_id].astype(np.float32)

        # Scale the stats
        stats_scaled = self.stats_scaler.transform(stats.reshape(1, -1)).flatten()  # Reshape to (4) for scaler
        stats_scaled = torch.tensor(stats_scaled, dtype=torch.float32)

        # Reshape and scale arr
        arr_flat = arr.reshape(-1, 1)
        arr_scaled_flat = self.arr_scaler.transform(arr_flat)
        arr_scaled = arr_scaled_flat.reshape(arr.shape)  # shape (1, 120, 5000) 

        # Transform scaled array to tensor
        arr_scaled = torch.tensor(arr_scaled, dtype=torch.float32)


        

        if self.data_name == "simple_test":
            # Prepare and scale target info (raw values, no scaling)
            target_info = dictlist_to_array(self.df_arrays_info[file_id], self.num_segments)
            target_info_scaled = self.target_scaler.transform(target_info)  # scale target info
            target_info_scaled = torch.tensor(target_info_scaled, dtype=torch.float32)

            

            return stats_scaled, arr_scaled, target_info_scaled ,file_id ,sensor_type
        else:

            return stats_scaled, arr_scaled,file_id ,sensor_type




