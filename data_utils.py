import pandas as pd
import numpy as np
from collections import defaultdict

def load_data(fname, maxlen):
    print("Loading and filtering data...")
    # Load MovieLens 1M
    df = pd.read_table(fname, sep='::', header=None, engine='python', names=['u','i','r','t'])
    
    # 1. Treat ratings >= 4 as positive
    df = df[df['r'] >= 4]
    
    # 2. Filter users with fewer than 5 interactions
    user_counts = df.groupby('u').size()
    df = df[df['u'].isin(user_counts[user_counts >= 5].index)]
    
    # 3. Remap IDs to be contiguous (1 to N)
    item_map = {old: i + 1 for i, old in enumerate(df['i'].unique())}
    df['i'] = df['i'].map(item_map)
    
    User = defaultdict(list)
    # Ensure chronological order
    df = df.sort_values(by=['u', 't'])
    for u, i in zip(df['u'], df['i']):
        User[u].append(i)
    
    usernum = df['u'].max()
    itemnum = len(item_map)
    
    train, val, test = {}, {}, {}
    for u in User:
        # Leave-one-out split
        train[u] = User[u][:-2]
        val[u] = [User[u][-2]]
        test[u] = [User[u][-1]]
        
    return train, val, test, usernum, itemnum