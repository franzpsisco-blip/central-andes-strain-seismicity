"""Reproduce Tables S7 and S8 from the shipped, deidentified analysis tables."""
from pathlib import Path
import pandas as pd

def run(folder):
    x=pd.read_csv(folder/'upper_pixel_ranks_centered.csv.gz')
    if x.duplicated(['source','pixel']).any():raise ValueError('Duplicate class pixel')
    x['difference_pp']=x.occupied5-x.occupied20
    sectors=x.groupby(['source','sector']).difference_pp.agg(['count','mean','sum']).reset_index()
    sectors['mean_after_omission_pp']=0.0
    for source,rows in sectors.groupby('source'):
        sectors.loc[rows.index,'mean_after_omission_pp']=(rows['sum'].sum()-rows['sum'])/(rows['count'].sum()-rows['count'])
    sectors.to_csv(folder/'latitude_sector_contrasts.csv',index=False)
    a=pd.read_csv(folder/'profile_weight_sensitivity.csv')
    print(a.pivot(index=['profile','period'],columns='weight',values='offset').round(2))
    return sectors

if __name__=='__main__':run(Path(__file__).resolve().parent)
