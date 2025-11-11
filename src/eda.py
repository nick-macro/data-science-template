"""
Exploratory Data Analysis for Titanic Dataset
"""
import polars as pl
import polars.selectors as cs


def load_data(file_path: str) -> pl.DataFrame:
    """Load the dataset from CSV file."""
    return pl.read_csv(file_path)


def basic_info(df: pl.DataFrame) -> None:
    """Display basic information about the dataset."""
    print("=" * 80)
    print("DATASET OVERVIEW")
    print("=" * 80)
    print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nColumn Names and Types:")
    print("-" * 80)
    for col, dtype in zip(df.columns, df.dtypes):
        print(f"  {col:20s} : {dtype}")
    print()


def summary_statistics(df: pl.DataFrame) -> None:
    """Display summary statistics for numerical columns."""
    print("=" * 80)
    print("SUMMARY STATISTICS - NUMERICAL COLUMNS")
    print("=" * 80)
    print(df.select(cs.numeric()).describe())
    print()


def categorical_summary(df: pl.DataFrame) -> None:
    """Display summary for categorical columns."""
    print("=" * 80)
    print("CATEGORICAL VARIABLES SUMMARY")
    print("=" * 80)

    categorical_cols = ['Sex', 'Pclass', 'Survived', 'Embarked']

    for col in categorical_cols:
        if col in df.columns:
            print(f"\n{col} - Value Counts:")
            print("-" * 40)
            value_counts = df.group_by(col).agg(
                pl.count().alias('count')
            ).sort('count', descending=True)
            print(value_counts)


def missing_values_analysis(df: pl.DataFrame) -> None:
    """Analyze missing values in the dataset."""
    print("=" * 80)
    print("MISSING VALUES ANALYSIS")
    print("=" * 80)

    # Calculate missing values
    missing_data = []
    for col in df.columns:
        null_count = df[col].null_count()
        total = len(df)
        percentage = (null_count / total) * 100
        missing_data.append({
            'Column': col,
            'Missing_Count': null_count,
            'Percentage': round(percentage, 2)
        })

    missing_df = pl.DataFrame(missing_data).sort('Missing_Count', descending=True)
    print(missing_df)
    print()


def survival_analysis(df: pl.DataFrame) -> None:
    """Analyze survival rates by different factors."""
    print("=" * 80)
    print("SURVIVAL ANALYSIS")
    print("=" * 80)

    # Overall survival rate
    survival_rate = df['Survived'].mean() * 100
    print(f"\nOverall Survival Rate: {survival_rate:.2f}%")

    # Survival by Sex
    if 'Sex' in df.columns:
        print("\nSurvival Rate by Sex:")
        print("-" * 40)
        by_sex = df.group_by('Sex').agg([
            pl.count().alias('Total'),
            pl.col('Survived').sum().alias('Survived'),
            (pl.col('Survived').mean() * 100).alias('Survival_Rate_%')
        ]).sort('Survival_Rate_%', descending=True)
        print(by_sex)

    # Survival by Class
    if 'Pclass' in df.columns:
        print("\nSurvival Rate by Passenger Class:")
        print("-" * 40)
        by_class = df.group_by('Pclass').agg([
            pl.count().alias('Total'),
            pl.col('Survived').sum().alias('Survived'),
            (pl.col('Survived').mean() * 100).alias('Survival_Rate_%')
        ]).sort('Pclass')
        print(by_class)

    # Survival by Embarked
    if 'Embarked' in df.columns:
        print("\nSurvival Rate by Embarked Port:")
        print("-" * 40)
        by_embarked = df.group_by('Embarked').agg([
            pl.count().alias('Total'),
            pl.col('Survived').sum().alias('Survived'),
            (pl.col('Survived').mean() * 100).alias('Survival_Rate_%')
        ]).sort('Survival_Rate_%', descending=True)
        print(by_embarked)

    print()


def age_analysis(df: pl.DataFrame) -> None:
    """Analyze age distribution."""
    print("=" * 80)
    print("AGE ANALYSIS")
    print("=" * 80)

    if 'Age' in df.columns:
        age_stats = df.select('Age').describe()
        print("\nAge Statistics:")
        print(age_stats)

        # Age groups
        print("\nAge Distribution by Groups:")
        print("-" * 40)
        age_grouped = df.with_columns(
            pl.when(pl.col('Age') < 18).then(pl.lit('Child (0-17)'))
            .when(pl.col('Age') < 35).then(pl.lit('Young Adult (18-34)'))
            .when(pl.col('Age') < 60).then(pl.lit('Adult (35-59)'))
            .otherwise(pl.lit('Senior (60+)'))
            .alias('Age_Group')
        ).group_by('Age_Group').agg([
            pl.count().alias('Count'),
            (pl.col('Survived').mean() * 100).alias('Survival_Rate_%')
        ]).sort('Age_Group')
        print(age_grouped)
    print()


def fare_analysis(df: pl.DataFrame) -> None:
    """Analyze fare distribution."""
    print("=" * 80)
    print("FARE ANALYSIS")
    print("=" * 80)

    if 'Fare' in df.columns:
        fare_stats = df.select('Fare').describe()
        print("\nFare Statistics:")
        print(fare_stats)

        # Fare by class
        if 'Pclass' in df.columns:
            print("\nAverage Fare by Passenger Class:")
            print("-" * 40)
            fare_by_class = df.group_by('Pclass').agg([
                pl.col('Fare').mean().alias('Avg_Fare'),
                pl.col('Fare').median().alias('Median_Fare'),
                pl.col('Fare').min().alias('Min_Fare'),
                pl.col('Fare').max().alias('Max_Fare')
            ]).sort('Pclass')
            print(fare_by_class)
    print()


def family_analysis(df: pl.DataFrame) -> None:
    """Analyze family relationships."""
    print("=" * 80)
    print("FAMILY ANALYSIS")
    print("=" * 80)

    if 'SibSp' in df.columns and 'Parch' in df.columns:
        # Create family size variable
        df_with_family = df.with_columns(
            (pl.col('SibSp') + pl.col('Parch') + 1).alias('Family_Size')
        ).with_columns(
            pl.when(pl.col('Family_Size') == 1).then(pl.lit('Alone'))
            .when(pl.col('Family_Size') <= 4).then(pl.lit('Small (2-4)'))
            .otherwise(pl.lit('Large (5+)'))
            .alias('Family_Category')
        )

        print("\nSurvival Rate by Family Size Category:")
        print("-" * 40)
        family_survival = df_with_family.group_by('Family_Category').agg([
            pl.count().alias('Count'),
            (pl.col('Survived').mean() * 100).alias('Survival_Rate_%')
        ]).sort('Survival_Rate_%', descending=True)
        print(family_survival)
    print()


def main():
    """Main function to run the EDA."""
    # Load data
    df = load_data('data/data.csv')

    # Run all analyses
    basic_info(df)
    summary_statistics(df)
    categorical_summary(df)
    missing_values_analysis(df)
    survival_analysis(df)
    age_analysis(df)
    fare_analysis(df)
    family_analysis(df)

    # Display first few rows
    print("=" * 80)
    print("SAMPLE DATA (First 10 rows)")
    print("=" * 80)
    print(df.head(10))
    print()

    print("=" * 80)
    print("EDA COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
