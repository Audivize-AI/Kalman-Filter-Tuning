import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
matplotlib.use('TkAgg')


def make_csv(input_file: str, output_file: str):
    with open(input_file, 'r') as raw:
        with open(output_file, 'w') as processed:
            processed.write('UUID,x,y,w,h,A,r\n')
            for line in raw.readlines():
                uuid = line[:4]
                box = list(map(float, line[6:-2].split(', ')))
                w = box[2]
                h = box[3]
                x = box[0] + w / 2
                y = box[1] + h / 3
                A = w * h
                r = w / h
                processed.write(f'{uuid},{x},{y},{w},{h},{A},{r}\n')


make_csv('rect_data.txt', 'rect_data.csv')
df = pd.read_csv('rect_data.csv')
widths = np.sqrt(df['A'])
n = 30
bins = np.linspace(min(widths), max(widths), n)
for i in range(len(bins) - 1):
    lower = bins[i]
    upper = bins[i+1]
    indices = list(map(lambda x: x[0], filter(lambda x: lower <= x[1] <= upper, enumerate(widths))))
    if indices:
        indices = np.asarray(indices)
        stds = [str(np.std(df[c][indices])) for c in ['w', 'h', 'A', 'r']]
        middle = (lower + upper) / 2
        print(f"{middle},{','.join(stds)}".replace(',', '\t'))

