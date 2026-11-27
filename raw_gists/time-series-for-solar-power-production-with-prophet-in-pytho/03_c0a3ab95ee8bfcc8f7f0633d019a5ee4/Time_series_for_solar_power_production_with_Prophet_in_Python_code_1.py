import pandas as pd
import datetime
%matplotlib inline
df = pd.read_csv("data/power.csv")
df.plot()