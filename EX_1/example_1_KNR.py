import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.neighbors



def prepare_country_stats(oecd_bli, gdp_per_capita):
 
    oecd_bli = oecd_bli[oecd_bli["INEQUALITY"] == "TOT"]
    oecd_bli = oecd_bli.pivot(index="Country", columns="Indicator", values="Value")
    
    gdp_per_capita.rename(columns={"2015": "GDP per capita"}, inplace=True)
    gdp_per_capita.set_index("Country", inplace=True)
    
    full_country_stats = pd.merge(left=oecd_bli, right=gdp_per_capita, 
                                  left_index=True, right_index=True)
    full_country_stats.sort_values(by="GDP per capita", inplace=True)
    
    remove_indices = [0, 1, 6, 8, 33, 34, 35]
    keep_indices = list(set(range(36)) - set(remove_indices))
    
    return full_country_stats[["GDP per capita", 'Life satisfaction']].iloc[keep_indices]

script_dir = os.path.dirname(os.path.abspath(__file__))
oecd_path = os.path.join(script_dir, "oecd_bli_2015.csv")
gdp_path = os.path.join(script_dir, "gdp_per_capita.csv")

oecd_bli = pd.read_csv(oecd_path, thousands=',')
gdp_per_capita = pd.read_csv(gdp_path, thousands=',', delimiter='\t',
                             encoding='latin1', na_values="n/a")

country_stats = prepare_country_stats(oecd_bli, gdp_per_capita)
X = np.c_[country_stats["GDP per capita"]]
y = np.c_[country_stats["Life satisfaction"]]

country_stats.plot(kind='scatter', x="GDP per capita", y='Life satisfaction')
plt.title("GDP per Capita vs. Life Satisfaction")
plt.show()

model = sklearn.neighbors.KNeighborsRegressor(n_neighbors=3)
model.fit(X, y)

X_new = [[22587]]
prediction = model.predict(X_new)
print(f"Predicted life satisfaction for Cyprus: {prediction[0][0]:.8f}")
