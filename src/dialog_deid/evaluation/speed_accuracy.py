import pandas as pd
from typing import List, Dict, Any

class SpeedAccuracyEvaluator:
    def analyze(self, results: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Analyze results across different speeds.
        Expected keys in results: 'speed', 'wer', 'ne_wer', 'wder', 'rtf'.
        """
        df = pd.DataFrame(results)
        return df

    def plot_curve(self, df: pd.DataFrame, x_col: str = "rtf", y_cols: List[str] = ["wer_drift"], out_path: str = "curve.png"):
        """
        Generate a Speed-Accuracy curve.
        X-axis: RTF (Real Time Factor)
        Y-axis: Relative WER Drift (or other error metric)
        Points are labeled with their playback speed.
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Set style
            sns.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # We expect df to have 'speed', 'rtf', and 'wer_drift' (or other y_cols)
            # We will plot one curve per model if 'model' column exists, otherwise just one curve
            
            if "model" not in df.columns:
                df["model"] = "WhisperX"
                
            # Filter for the primary y_col (assuming single Y metric for now based on request)
            y_col = y_cols[0]
            
            # Aggregate by model and speed to get mean RTF and mean Error
            agg_df = df.groupby(["model", "speed"]).agg({
                x_col: "mean",
                y_col: "mean"
            }).reset_index()
            
            # Plot lines
            sns.lineplot(
                data=agg_df,
                x=x_col,
                y=y_col,
                hue="model",
                style="model",
                markers=True,
                dashes=False,
                ax=ax,
                linewidth=2,
                markersize=8
            )
            
            # Add labels for each point (speed factor)
            for i, row in agg_df.iterrows():
                ax.text(
                    row[x_col], 
                    row[y_col], 
                    f"{row['speed']}x", 
                    fontsize=9, 
                    ha='right', 
                    va='bottom'
                )
            
            ax.set_xlabel("Real-Time Factor (RTF)")
            ax.set_ylabel("1x-Relative WER Drift (%)")
            ax.set_title("Speed-Accuracy Trade-off: Time-Compressed ASR")
            
            # Invert X axis if desired? Usually lower RTF is better (faster). 
            # But standard is just to plot it. 
            # If RTF is on X, faster is to the left.
            
            plt.tight_layout()
            plt.savefig(out_path, dpi=300)
            plt.close()
            print("Plot saved.")
            
        except ImportError:
            print("Matplotlib or Seaborn not installed, skipping plot.")
        except Exception as e:
            print(f"Failed to plot: {type(e).__name__}")
