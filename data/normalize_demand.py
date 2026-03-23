import pandas as pd

# 处理 electricity_price_5min.csv 文件
print("=" * 50)
print("处理 electricity_price_5min.csv")
print("=" * 50)
input_file1 = 'data5min/electricity_price_5min.csv'
output_file1 = 'data5min/electricity_price_5min_normalized.csv'

# 读取数据
df1 = pd.read_csv(input_file1)

# 找到demand列的最大值
max_demand = df1['demand'].max()
print(f"最大demand值: {max_demand}")

# 对demand列进行归一化处理
df1['demand'] = df1['demand'] / max_demand
print(f"归一化后demand值范围: [{df1['demand'].min()}, {df1['demand'].max()}]")

# 保存到新文件
df1.to_csv(output_file1, index=False)
print(f"归一化后的数据已保存到: {output_file1}")

# 处理 wind_solar_5min_3days.csv 文件
print("\n" + "=" * 50)
print("处理 wind_solar_5min_3days.csv")
print("=" * 50)
input_file2 = 'data5min/wind_solar_5min_3days.csv'
output_file2 = 'data5min/wind_solar_5min_3days_normalized.csv'

# 读取数据
df2 = pd.read_csv(input_file2)

# 找到wind_power列的最大值
max_wind = df2['wind_power'].max()
print(f"最大wind_power值: {max_wind}")

# 对wind_power列进行归一化处理
df2['wind_power'] = df2['wind_power'] / max_wind
print(f"归一化后wind_power值范围: [{df2['wind_power'].min()}, {df2['wind_power'].max()}]")

# 找到solar_power列的最大值
max_solar = df2['solar_power'].max()
print(f"最大solar_power值: {max_solar}")

# 对solar_power列进行归一化处理
df2['solar_power'] = df2['solar_power'] / max_solar
print(f"归一化后solar_power值范围: [{df2['solar_power'].min()}, {df2['solar_power'].max()}]")

# 保存到新文件
df2.to_csv(output_file2, index=False)
print(f"归一化后的数据已保存到: {output_file2}")

print("\n" + "=" * 50)
print("所有文件处理完成！")
print("=" * 50)
