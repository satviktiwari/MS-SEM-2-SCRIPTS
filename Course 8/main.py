"""
Stock Data Pipeline - 5 Stage Process
Stage 1: Environment Setup and Data Understanding
Stage 2: Loading Data and Window-Based Processing
Stage 3: Data Cleaning and Validation
Stage 4: Analytical Processing
Stage 5: Result Export
"""

import csv
import os
import pandas as pd
from datetime import datetime
from pathlib import Path

# Configuration
DATA_FILE_PATH = "data/Mastercard_stock.csv"
WINDOW_SIZE = 10  # Process 10 rows per run
OFFSET_FILE = "offset.txt"  # To track processed rows between runs

# ============================================================================
# STAGE 1: Environment Setup and Data Understanding
# ============================================================================

def stage_1_understand_dataset():
    """
    Stage 1: Understand the dataset structure and verify it exists.
    """
    print("\n" + "="*70)
    print("STAGE 1: Environment Setup and Data Understanding")
    print("="*70)
    
    # Check if dataset exists
    if not os.path.exists(DATA_FILE_PATH):
        print(f"ERROR: Dataset not found at {DATA_FILE_PATH}")
        return False
    
    print(f"✓ Dataset found at: {DATA_FILE_PATH}")
    print(f"✓ File format: CSV")
    
    # Load and display dataset structure
    df = pd.read_csv(DATA_FILE_PATH)
    print(f"\nDataset Structure:")
    print(f"  - Total rows: {len(df)}")
    print(f"  - Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    print(f"\nColumn Information:")
    print(f"  - Date: Timestamp column")
    print(f"  - Open, High, Low, Close: Stock price values (numeric)")
    print(f"  - Volume: Trading volume (numeric)")
    print(f"  - Dividends, Stock Splits: Additional metrics (numeric)")
    
    return True

# ============================================================================
# STAGE 2: Loading Data and Window-Based Processing
# ============================================================================

def get_current_offset():
    """
    Retrieve the offset from the previous run.
    The offset tells us which row to start from in the current run.
    """
    if os.path.exists(OFFSET_FILE):
        with open(OFFSET_FILE, 'r') as f:
            try:
                return int(f.read().strip())
            except ValueError:
                return 0
    return 0

def save_offset(offset):
    """
    Save the offset for the next run.
    """
    with open(OFFSET_FILE, 'w') as f:
        f.write(str(offset))

def stage_2_load_data_window():
    """
    Stage 2: Load data using window-based processing.
    Process only WINDOW_SIZE rows per execution.
    """
    print("\n" + "="*70)
    print("STAGE 2: Loading Data and Window-Based Processing")
    print("="*70)
    
    # Get the offset from the previous run
    current_offset = get_current_offset()
    print(f"Current offset (rows already processed): {current_offset}")
    print(f"Window size: {WINDOW_SIZE} rows")
    print(f"Will process rows from {current_offset} to {current_offset + WINDOW_SIZE}")
    
    # Load the dataset
    df = pd.read_csv(DATA_FILE_PATH)
    
    # Extract the window
    window_data = df.iloc[current_offset:current_offset + WINDOW_SIZE].copy()
    
    print(f"✓ Loaded {len(window_data)} rows for processing")
    print(f"\nData window:")
    print(window_data)
    
    return window_data, current_offset

# ============================================================================
# STAGE 3: Data Cleaning and Validation
# ============================================================================

def stage_3_clean_and_validate(window_data):
    """
    Stage 3: Clean and validate the data.
    - Remove whitespace
    - Convert timestamps to readable dates
    - Remove rows with missing values
    - Validate numeric columns
    - Remove rows with invalid prices (zero or negative)
    """
    print("\n" + "="*70)
    print("STAGE 3: Data Cleaning and Validation")
    print("="*70)
    
    cleaned_rows = []
    skipped_rows = 0
    
    for idx, row in window_data.iterrows():
        try:
            # Strip whitespace from all string values
            cleaned_row = {key: (value.strip() if isinstance(value, str) else value) 
                          for key, value in row.items()}
            
            # Convert date to readable format
            date_str = cleaned_row['Date']
            readable_date = pd.to_datetime(date_str).strftime("%Y-%m-%d")
            cleaned_row['Date'] = readable_date
            
            # Validate and convert numeric columns
            numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
            for col in numeric_cols:
                if pd.isna(cleaned_row[col]) or cleaned_row[col] == '':
                    # Skip rows with missing values
                    raise ValueError(f"Missing value in {col}")
                
                value = float(cleaned_row[col])
                
                # Validate prices (High and Low should be positive)
                if col in ['High', 'Low', 'Open', 'Close']:
                    if value <= 0:
                        raise ValueError(f"Invalid price in {col}: {value}")
                
                cleaned_row[col] = value
            
            cleaned_rows.append(cleaned_row)
        
        except Exception as e:
            skipped_rows += 1
            print(f"  Skipped row {idx}: {str(e)}")
    
    print(f"✓ Processed {len(cleaned_rows)} valid rows")
    print(f"✓ Skipped {skipped_rows} invalid rows")
    
    if cleaned_rows:
        print(f"\nCleaned data sample:")
        for row in cleaned_rows[:3]:
            print(f"  {row}")
    
    return cleaned_rows

# ============================================================================
# STAGE 4: Analytical Processing
# ============================================================================

def stage_4_analyze_data(cleaned_rows):
    """
    Stage 4: Analyze the cleaned data.
    Find the highest and lowest stock prices in the window.
    """
    print("\n" + "="*70)
    print("STAGE 4: Analytical Processing")
    print("="*70)
    
    if not cleaned_rows:
        print("No cleaned data to analyze")
        return None
    
    # Find highest stock price
    highest_row = max(cleaned_rows, key=lambda x: x['High'])
    highest_price = highest_row['High']
    highest_date = highest_row['Date']
    
    # Find lowest stock price
    lowest_row = min(cleaned_rows, key=lambda x: x['Low'])
    lowest_price = lowest_row['Low']
    lowest_date = lowest_row['Date']
    
    # Get date range
    first_date = cleaned_rows[0]['Date']
    last_date = cleaned_rows[-1]['Date']
    
    print(f"✓ Analysis completed")
    print(f"\nResults:")
    print(f"  - Highest stock price: ${highest_price:.2f} on {highest_date}")
    print(f"  - Lowest stock price: ${lowest_price:.2f} on {lowest_date}")
    print(f"  - Date range: {first_date} to {last_date}")
    
    results = {
        'highest_price': highest_price,
        'highest_date': highest_date,
        'lowest_price': lowest_price,
        'lowest_date': lowest_date,
        'first_date': first_date,
        'last_date': last_date
    }
    
    return results

# ============================================================================
# STAGE 5: Result Export
# ============================================================================

def stage_5_export_results(results):
    """
    Stage 5: Export the analytical results to a CSV file.
    The filename is based on the date range of processed records.
    """
    print("\n" + "="*70)
    print("STAGE 5: Result Export")
    print("="*70)
    
    if not results:
        print("No results to export")
        return
    
    # Generate filename based on date range
    first_date = results['first_date'].replace('-', '')
    last_date = results['last_date'].replace('-', '')
    output_filename = f"output_{first_date}_to_{last_date}.csv"
    
    # Create output data
    output_data = [
        {
            'Metric': 'Highest Stock Price',
            'Value': f"${results['highest_price']:.2f}",
            'Date': results['highest_date']
        },
        {
            'Metric': 'Lowest Stock Price',
            'Value': f"${results['lowest_price']:.2f}",
            'Date': results['lowest_date']
        }
    ]
    
    # Write to CSV file
    with open(output_filename, 'w', newline='') as csvfile:
        fieldnames = ['Metric', 'Value', 'Date']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        writer.writerows(output_data)
    
    print(f"✓ Results exported to: {output_filename}")
    print(f"\nExported data:")
    for row in output_data:
        print(f"  {row}")

# ============================================================================
# MAIN PIPELINE EXECUTION
# ============================================================================

def main():
    """
    Execute the complete 5-stage data pipeline.
    """
    print("\n" + "#"*70)
    print("# STOCK DATA PIPELINE - COMPLETE EXECUTION")
    print("#"*70)
    
    # Stage 1: Understand dataset
    if not stage_1_understand_dataset():
        return
    
    # Stage 2: Load data window
    window_data, current_offset = stage_2_load_data_window()
    
    # Stage 3: Clean and validate
    cleaned_rows = stage_3_clean_and_validate(window_data)
    
    # Stage 4: Analyze data
    results = stage_4_analyze_data(cleaned_rows)
    
    # Stage 5: Export results
    if results:
        stage_5_export_results(results)
    
    # Save offset for next run
    next_offset = current_offset + len(cleaned_rows)
    save_offset(next_offset)
    print(f"\n✓ Offset saved for next run: {next_offset}")
    
    print("\n" + "#"*70)
    print("# PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
    print("#"*70 + "\n")

if __name__ == "__main__":
    main()
