import csv
import pandas as pd

path = "/data/dadmah/gonwal2/Documents/datasets/Datasets_raw/ALL_pp1_datasplit_csvs/AHEAD_train.csv"

with open(path, mode='r') as file:
    csv_reader = csv.reader(file)
    for row in csv_reader:
        file_path = row[0]  # Assuming the full path is in the first column
        print(f"Processing file: {file_path}")
        # You can add your file processing logic here

