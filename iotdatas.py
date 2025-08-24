import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#lets create random data

np.random.seed(50)

#time series

times = pd.date_range('2025-08-11 00:00', periods=24, freq='H') #freq = H means hourly periods

#lets add temperature datas
temperature = np.random.normal(25, 3, 24).round(2) #it means 25 degrees with a standard deviation of 3

#lets add humidity datas
humidity = np.random.randint(40, 71, 24) #it means humidity between 40% and 70%

#in real life project, we can get these datas from sensors and every sensor has its own id
sensor_id = np.random.choice(['sensor_1', 'sensor_2', 'sensor_3'], 24) #means we have 3 sensors and we get data from them

print("first 5 degrees of temperature:", temperature[:5])
print("first 5 humidity values:", humidity[:5])

#lets create a dataframe
df = pd.DataFrame({
    'time': times,
    'temperature': temperature,
    'humidity': humidity,
    'sensor_id': sensor_id
})

print(df.head())  # Display the first few rows of the DataFrame

#lets save this dataframe to a csv file
df.to_csv('iot_data.csv', index=False)

#lets plot the data
plt.figure(figsize=(10, 5))
plt.plot(df['time'], df['temperature'], label='Temperature (°C)', marker='o')
plt.plot(df['time'], df['humidity'], label='Humidity (%)', marker='x')
plt.xlabel('Time')
plt.ylabel('Values')
plt.title("IoT Sensor Data Analysis")
plt.legend()
plt.grid(True)
plt.show()

print(df[df["temperature"] > 27])

print(f"Average temperature: {df['temperature'].mean():.2f}°C")
print(f"Max humidity: {df['humidity'].max()}%")
print("\nAverage temperature per sensor:")
print(df.groupby('sensor_id')['temperature'].mean())

