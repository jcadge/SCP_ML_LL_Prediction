import ast
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultSingleObjectiveTermination

import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = Path("./models")
DATA_DIR = Path("./data")

OPT_DIR = Path("./optimization_results")
OPT_DIR.mkdir(parents=True, exist_ok=True)

# load the model of choice
MODEL_NAME = "RF-21"
with open(MODELS_DIR / f"{MODEL_NAME}.pkl", "rb") as f:
    model = pickle.load(f)

# load the features dataframe
df = pd.read_csv(DATA_DIR / "cleaned_data_with_splits.csv", index_col=0)

# load the model data
df_model = pd.read_csv(MODELS_DIR / f"{MODEL_NAME.split("-")[0].lower()}_model_results.csv", index_col=0)

# get the feature names for the model of choice
feature_names = df_model.loc[df_model['model_num'] == int(MODEL_NAME.split("-")[1]), 'features'].values[0]
if isinstance(feature_names, str):
    feature_names = ast.literal_eval(feature_names)

# inspect the range of features already examined in the dataset
# print(df[feature_names].describe())

# get the observed bounds
observed_min = df[feature_names].min()
observed_max = df[feature_names].max()

print("Minimum:")
print(observed_min)

print("\nMaximum:")
print(observed_max)

# allow a controlled extrapolation beyond the observed bounds - this will do 20%
extrapolation = 0.20

descriptor_range = observed_max - observed_min

lower_bounds = (
    observed_min - extrapolation * descriptor_range
)

# enforce physical lower limits of 0 for certain features
zero_floor_features = ["LPP", "Hole_Tunneling_Barrier", "Linear_Dipole_abs"]
for feat in zero_floor_features:
    if feat in lower_bounds.index:
        lower_bounds[feat] = max(lower_bounds[feat], 0)

lower_bounds = lower_bounds.values

upper_bounds = (
    observed_max + extrapolation * descriptor_range
).values

# create a basic pymoo problem class for the optimization
class PolymerOptimizationProblem(ElementwiseProblem):

    def __init__(
        self,
        model,
        feature_names,
        lower_bounds,
        upper_bounds
    ):

        super().__init__(
            n_var=len(feature_names),
            n_obj=1,
            xl=lower_bounds,
            xu=upper_bounds
        )

        self.model = model
        self.feature_names = feature_names


    def _evaluate(self, x, out, *args, **kwargs):

        x = np.array(x, dtype=float)

        if "Num_Monomers" in self.feature_names:
            idx = self.feature_names.index("Num_Monomers")
            x[idx] = max(2, round(x[idx]))

        X_new = pd.DataFrame(
            [x],
            columns=self.feature_names
        )

        predicted_property = self.model.predict(X_new)[0]

        # pymoo minimizes.
        # Negative value means maximize the predicted property.
        out["F"] = -predicted_property

# set up the problem
problem = PolymerOptimizationProblem(
    model=model,
    feature_names=feature_names,
    lower_bounds=lower_bounds,
    upper_bounds=upper_bounds
)

# run the genetic algorithm optimization
algorithm = GA(
    pop_size=200,
    eliminate_duplicates=True
)

# set up termination criteria for the optimization
termination = DefaultSingleObjectiveTermination(
    xtol=1e-5,
    cvtol=1e-6,
    ftol=1e-4,
    period=15,
    n_max_gen=300,
    n_max_evals=100000
)

result = minimize(
    problem,
    algorithm,
    termination=termination,
    seed=42,
    verbose=True,
    save_history=True
)

# plot the convergence of the optimization

# objective values tracked per generation
# F is the best objective in each generation (from the current optimum)
# f_avg is the average objective across the generation population
history_F = [entry.opt.get("F")[0] for entry in result.history]
history_f_avg = [entry.pop.get("F").mean() for entry in result.history]

plt.plot(-np.array(history_F), label="best F")
plt.plot(-np.array(history_f_avg), label="avg F")
plt.xlabel("Generation")
plt.ylabel("Objective Function Value")
plt.title(f"Convergence of the Optimization (model {MODEL_NAME})")
plt.legend()
plt.savefig(OPT_DIR / f"optimization_convergence_{MODEL_NAME}.png")

# look at the optimums found
X_candidates = result.pop.get("X")

candidates = pd.DataFrame(
    X_candidates,
    columns=feature_names
)

if "Num_Monomers" in feature_names:
    candidates["Num_Monomers"] = candidates["Num_Monomers"].round().clip(lower=2).astype(int)

candidates["Predicted_Property"] = model.predict(
    candidates[feature_names]
)

candidates = candidates.sort_values(
    "Predicted_Property",
    ascending=False
)



print("Top 20 candidates:")
print(candidates.head(20))

print("\nMaximum property value in dataset:")
print(df["LL"].max())

print("Maximum RF prediction on the data:")
print(model.predict(df[feature_names]).max())

print("pymoo optimum:")
print(candidates["Predicted_Property"].max())

candidates.to_csv(OPT_DIR / f"optimization_candidates_{MODEL_NAME}.csv", index=False)