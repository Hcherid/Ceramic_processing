import h5py
import glob
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def get_file_names():
    return [os.path.basename(f) for f in glob.glob("./Data/*tprj")]


class HDF5Handler:
    def __init__(self, file_name):
        self.n = None
        self.m = None
        self.path = file_name
        self.file = h5py.File(file_name)['TerapulseDocument']

    @staticmethod
    def measurements(f):
        return f['Measurements']

    @staticmethod
    def get_ref_data(measurements):
        return measurements['Ref Data']

    @staticmethod
    def get_image_data(measurements):
        return measurements['Image Data']

    @staticmethod
    def get_spectra_data(measurements):
        return measurements['Spectra Data']

    @staticmethod
    def get_keys_dic(measurements, data_type='Image Data'):
        dic = {}
        keys = measurements[data_type].keys()
        for k in keys:
            sName = measurements[data_type][k]['sample'].attrs['SampleName']
            assert len(sName) == 1, 'Len problem'
            dic[sName[0][0]] = k
        return dic

    def get_all_available_measurements(self, data_type="Image Data"):
        '''
        Getting the dictionnary of all measurements inside the .tprj file

        :data_type: 'Ref Data', 'Image Data' or 'Spectra Data' 
        '''

        keys = []
        with h5py.File(f'{self.path}', 'r') as file:
            measurements = file['TerapulseDocument']['Measurements']
            dic = self.get_keys_dic(measurements, data_type)

            for key in dic.keys():
                keys.append(key)

        return keys

    def get_data_df( self, s_name, data_type='Image Data'):
        with h5py.File(f'{self.path}', 'r') as file:
            measurements = file['TerapulseDocument']['Measurements']
            dic = self.get_keys_dic(measurements, data_type=data_type)
            if data_type == 'Image Data':
                df_data = pd.DataFrame(self.get_image_data(measurements)[dic[s_name]]['sample']['data'][:])
                df_data = df_data.iloc[:, 3:].reset_index(drop=True).T.reset_index(drop=True)
            elif data_type == 'Spectra Data':
                df_data = pd.DataFrame(self.get_spectra_data(measurements)[dic[s_name]]['sample']['ydata'][:])
                df_data = df_data.reset_index(drop=True)
                df_data_x = pd.DataFrame(self.get_spectra_data(measurements)[dic[s_name]]['sample']['xdata'][:])
                df_data_x = df_data_x.reset_index(drop=True)
                return df_data, df_data_x
            elif data_type == 'Ref Data':
                df_data = pd.DataFrame(self.get_ref_data(measurements)[dic[s_name]]['sample']['ydata'][:])
                df_data = df_data.reset_index(drop=True)
            else:
                raise ValueError("Invalid data type. Choose 'Image Data' or 'Spectra Data'")
            return df_data

    def get_shape_df(self, s_name, data_type='Image Data'):
        with h5py.File(f'{self.path}', 'r') as file:
            measurements = file['TerapulseDocument']['Measurements']
            dic = self.get_keys_dic(measurements, data_type='Image Data')
            if data_type == 'Image Data':
                df_data = pd.DataFrame(self.get_image_data(measurements)[dic[s_name]]['sample']['line'][:])
            else:
                raise ValueError("Invalid data type. Choose 'Image Data'")
            return len(df_data), np.max(df_data), df_data

    # Only works if a reference data have been acquired, create some error messages
    def get_time_axis(self):
        with h5py.File(f'{self.path}', 'r') as file:
            spectra = list(file['TerapulseDocument']['Measurements']["Ref Data"].keys())[0]
            time_axis = file['TerapulseDocument']['Measurements']["Ref Data"][spectra]['sample']['xdata'][:]
            
        return time_axis[:,0]
    
class DataCubeTHz:

    def __init__(self, file_path):
        self.file_path = file_path

    def build_datacube(self, key):

        measurement = HDF5Handler(self.file_path).get_data_df(key) 

        """2D A-scan DataFrame (x, y, 2048 samples) -> 3D datacube [x, y, time] + x scale and y scale."""
        x = measurement[0].to_numpy()
        y = measurement[1].to_numpy()
        signals = measurement.iloc[:, 2:].to_numpy()

        # Scan lines = runs of constant y (isolated stray points are ignored)
        edges = np.flatnonzero(np.diff(y, prepend=np.nan, append=np.nan))
        runs = np.diff(edges)
        runs = runs[runs > 1]
        ny = len(runs)                 # number of scan lines
        nx = np.bincount(runs).argmax()  # points per line (most common length)

        # Regular (x, y) grid, then nearest measured A-scan for each grid point
        xs = np.linspace(x.min(), x.max(), nx)
        ys = np.linspace(y.min(), y.max(), ny)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        _, idx = cKDTree(np.column_stack([x, y])).query(
            np.column_stack([gx.ravel(), gy.ravel()]))

        return signals[idx].reshape(nx, ny, -1), xs, ys