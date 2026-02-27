import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

CSV_PATH = Path(__file__).parent / "hyperparameter_grid.csv"
OUT_DIR = Path(__file__).parent
LOSS_FUNCTIONS = ["listwise_loss", "pairwise_margin_loss"]
LEARNING_RATES = [5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6]

if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)

    for loss_fn in LOSS_FUNCTIONS:
        df_loss = df[df["loss_function"] == loss_fn]

        fig = go.Figure()

        for lr in LEARNING_RATES:
            df_lr = df_loss[df_loss["learning_rate"] == lr]

            fig.add_trace(
                go.Scatter(
                    x=df_lr["epoch"],
                    y=df_lr["train_loss"],
                    mode="lines",
                    name=f"Train (lr={lr:.0e})",
                    visible=False,
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=df_lr["epoch"],
                    y=df_lr["val_loss"],
                    mode="lines",
                    name=f"Validation (lr={lr:.0e})",
                    visible=False,
                )
            )

        fig.data[0].visible = True
        fig.data[1].visible = True

        buttons = []
        for i, lr in enumerate(LEARNING_RATES):
            visibility = [False] * len(fig.data)
            start = i * 2   # traces per plot
            visibility[start] = True
            visibility[start + 1] = True

            buttons.append(
                dict(
                    label=f"lr = {lr:.0e}",
                    method="update",
                    args=[
                        {"visible": visibility},
                        {"title": {"text": f"{loss_fn} — Learning rate: {lr:.0e}"}},
                    ],
                )
            )

        fig.update_layout(
            template="plotly_white",
            title=f"Loss Plot ({loss_fn}, {LEARNING_RATES[0]:.0e})",
            xaxis_title="Epoch",
            yaxis_title="Loss",
            updatemenus=[
                dict(
                    buttons=buttons,
                    direction="down",
                    x=1.02,
                    y=1.0,
                    showactive=True,
                )
            ],
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
            ),
        )

        fig.write_html(OUT_DIR / f"{loss_fn}_plot.html")
