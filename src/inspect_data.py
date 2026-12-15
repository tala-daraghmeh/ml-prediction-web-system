import pandas as pd # for data manipulation and analysis
from pathlib import Path 
csv_path=Path(__file__).parent.parent / "data"/ "dataset.csv"
df=pd.read_csv(csv_path)
print(df.describe().to_string())

