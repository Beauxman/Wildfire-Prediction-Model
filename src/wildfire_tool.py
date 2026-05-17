import pandas as pd
import joblib

def predict_fire_details():
    try:
        regressor = joblib.load('rf_regressor.pkl')
        classifier = joblib.load('rf_classifier.pkl')

        model_columns = [
            'Year', 'Day of Week', 'Month', 'Cause',
            'Agency_BIA', 'Agency_BLM', 'Agency_CCO', 'Agency_CDF', 'Agency_DOD',
            'Agency_FWS', 'Agency_LRA', 'Agency_NPS', 'Agency_OTH', 'Agency_USF'
        ]
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    mae_value = joblib.load('mae_value.pkl')

    days = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
    months = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
              "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12}
    causes = {"lightning": 1, "equipment": 2, "smoking": 3, "campfire": 4, "debris": 5, "arson": 7,
              "playing with fire": 8, "miscellaneous": 9, "vehicle": 10, "powerline": 11, "structure": 12, "undetermined": 14}

    available_agencies = [col.replace("Agency_", "") for col in model_columns if "Agency_" in col]

    print("--- California Wildfire Comprehensive Predictor ---")

    try:
        year = int(input("Enter Year (e.g., 2026): "))

        print(f"Options: {', '.join(days.keys()).title()}")
        day_input = input("Enter Day: ").lower()
        day_val = days.get(day_input, 0)

        print(f"Options: {', '.join(months.keys()).title()}")
        month_input = input("Enter Month: ").lower()
        month_val = months.get(month_input, 7)

        print(f"Options: {', '.join(causes.keys()).title()}")
        cause_input = input("Enter Cause: ").lower()
        cause_val = causes.get(cause_input, 14)

        print(f"Options: {', '.join(available_agencies)}")
        agency_input = input("Enter Agency: ").upper()
    except ValueError:
        print("Error: Please enter a valid numeric year.")
        return

    input_dict = {col: 0 for col in model_columns}

    input_dict['Year'] = year
    input_dict['Day of Week'] = day_val
    input_dict['Month'] = month_val
    input_dict['Cause'] = cause_val

    agency_col = f"Agency_{agency_input}"
    if agency_col in input_dict:
        input_dict[agency_col] = 1

    full_input = pd.DataFrame([input_dict]).astype(float)
    full_input = full_input[model_columns]

    try:
        predicted_acres = regressor.predict(full_input)[0]
        predicted_category = classifier.predict(full_input)[0]
        cat_output = str(predicted_category).upper()
    except Exception as e:
        print(f"Prediction Error: {e}")
        return

    print("\n" + "="*40)
    print(f"ANALYSIS FOR: {day_input.title()}, {month_input.title()} {year}")
    print("-" * 40)
    print(f"PREDICTED SIZE:     {predicted_acres:.2f} acres")
    print(f"CONFIDENCE MARGIN:  ±{mae_value:.2f} acres")
    print(f"RISK CLASSIFICATION: {cat_output}")
    print("="*40)

if __name__ == "__main__":
    predict_fire_details()
