#Collect World Bank indicators for crisis prediction

import pandas as pd
import requests
from pathlib import Path

#Define indicatiors
indicators={"gdp_per_capita": "NY.GDP.PCAP.CD", "unemployment_rate": "SL.UEM.TOTL.ZS"}

#use historical economic data
year=2024

#Retrieve indicator data from the World Bank
def get_indicator(indicator_code, feature_name):
    url=f"https://api.worldbank.org/v2/country/all/indicator/{indicator_code}"

    params={
        "date": year,
        "format": "json",
        "per_page": 400
    }

    response=requests.get(url,params=params, timeout=30)
    response.raise_for_status()

    data=response.json()[1]

    records=[]

    for item in data:
        records.append({
            "iso3": item["countryiso3code"], 
            feature_name:item["value"]
        })

    records=[record for record in records if record["iso3"]]
    return pd.DataFrame(records)

#Download World Bank indicators
gdp=get_indicator(indicators["gdp_per_capita"], "gdp_per_capita")

unemployment=get_indicator(indicators["unemployment_rate"], "unemployment_rate")

#Combine indicators using country codes
world_bank=gdp.merge(unemployment, on="iso3", how="outer", validate="one_to_one")

#Create directory for World Bank data
output_path=Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)

#Save World Bank indicators
world_bank.to_csv(output_path/"world_bank_indicators.csv", index=False)

print(world_bank.head())
print("World Bank data saved successfully")



