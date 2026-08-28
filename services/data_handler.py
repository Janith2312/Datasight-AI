import pandas as pd


def load_data(file):

    if file.name.endswith(".csv"):

        df = pd.read_csv(file)

    elif file.name.endswith(".xlsx"):

        df = pd.read_excel(file)

    elif file.name.endswith(".xls"):

        df = pd.read_excel(file)

    else:

        raise ValueError(
            "Unsupported file format"
        )

    return df


def get_summary(df):

    summary = {

        "rows": df.shape[0],

        "columns": df.shape[1],

        "column_names": list(df.columns),

        "data_types": df.dtypes.astype(str),

        "missing_values": df.isnull().sum()

    }

    return summary