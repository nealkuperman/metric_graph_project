import pandas as pd
import matplotlib.pyplot as plt

def plot_time_step(_fig, _ax, x, u, method, edge_id, step, label):
    _ax.plot(x, u, marker="o", label=label)


if __name__ == "__main__":
    df = pd.read_csv("experiments/rk4_vs_backward_euler.csv")
    # rk4 = df[df["method"] == "RK4"]
    final = df[df["step"] == df["step"].max()]   # last time step
    x = final["x"].to_numpy()
    u = final["u"].to_numpy()
    # print(rk4.head())
    # print(final.head())

    print(final["method"].unique())
    for edge_id in final["edge"].unique():
        for method in final["method"].unique():
            print(f"Edge {edge_id}, Method {method}")
            print(final[(final["edge"] == edge_id) & (final["method"] == method)])
            print("-" * 60)
    fig, ax = plt.subplots(3, 2, figsize=(10, 10), sharex=True, sharey=True)
    for i, edge_id in enumerate(final["edge"].unique()):
        for j, method in enumerate(final["method"].unique()):
            u = final[(final["edge"] == edge_id) & (final["method"] == method)]["u"].to_numpy()
            x = final[(final["edge"] == edge_id) & (final["method"] == method)]["x"].to_numpy()
            ax[i, j].plot(x, u, marker="o", label=f"{method} {edge_id}")
    plt.show()
        # for i, edge_id in enumerate(final["edge_id"].unique()):
    #     plot_time_step(fig, ax[i], x, u, "RK4", edge_id, final["step"].max(), f"RK4 {edge_id}")
    # plt.show()