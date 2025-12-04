import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("C:/Users/madhu/Downloads/Unemployment in India.csv")

# --- Data Cleaning ---
data.columns = [col.strip().replace(" ", "_") for col in data.columns]

# Convert date to datetime
data['Date'] = pd.to_datetime(data['Date'], dayfirst=True, errors='coerce')

# Drop rows with missing important data
data = data.dropna(subset=['Region', 'Date', 'Estimated_Unemployment_Rate_(%)'])

# --- MENU SYSTEM ---
def show_menu():
    print("\n📊 Select which graph you want to display:")
    print("1️⃣  Overall Unemployment Rate Trend (India)")
    print("2️⃣  COVID-19 Impact (2020–2021)")
    print("3️⃣  Average Unemployment Rate by Region")
    print("4️⃣  Average Unemployment Rate by Month")
    print("5️⃣  Exit")
    return input("\nEnter your choice (1-5): ")

# --- Visualization Functions ---

def overall_trend():
    plt.figure(figsize=(10,6))
    sns.lineplot(x='Date', y='Estimated_Unemployment_Rate_(%)', data=data, color='blue')
    plt.title("Unemployment Rate Trend Over Time (India)")
    plt.xlabel("Date")
    plt.ylabel("Unemployment Rate (%)")
    plt.show()

def covid_impact():
    covid_data = data[(data['Date'].dt.year >= 2020) & (data['Date'].dt.year <= 2021)]
    plt.figure(figsize=(10,6))
    sns.lineplot(x='Date', y='Estimated_Unemployment_Rate_(%)', data=covid_data, color='red')
    plt.title("Impact of COVID-19 on Unemployment (2020–2021)")
    plt.xlabel("Date")
    plt.ylabel("Unemployment Rate (%)")
    plt.show()

def region_comparison():
    avg_region = data.groupby('Region')['Estimated_Unemployment_Rate_(%)'].mean().sort_values(ascending=False)
    plt.figure(figsize=(10,6))
    avg_region.plot(kind='bar', color='skyblue')
    plt.title("Average Unemployment Rate by Region")
    plt.ylabel("Unemployment Rate (%)")
    plt.xlabel("Region")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def monthly_trend():
    data['Month'] = data['Date'].dt.month_name()
    monthly_avg = data.groupby('Month')['Estimated_Unemployment_Rate_(%)'].mean()
    order = ['January','February','March','April','May','June','July','August','September','October','November','December']
    plt.figure(figsize=(10,6))
    sns.barplot(x=monthly_avg.index, y=monthly_avg.values, order=order, palette='coolwarm')
    plt.title("Average Unemployment Rate by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Unemployment Rate (%)")
    plt.xticks(rotation=45)
    plt.show()

# --- Main Loop ---
while True:
    choice = show_menu()
    if choice == '1':
        overall_trend()
    elif choice == '2':
        covid_impact()
    elif choice == '3':
        region_comparison()
    elif choice == '4':
        monthly_trend()
    elif choice == '5':
        print("Exiting... ✅")
        break
    else:
        print("❌ Invalid choice. Please select 1–5.")
