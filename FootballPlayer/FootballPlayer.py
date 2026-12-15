import pandas as pd
from sklearn import tree
import subprocess
import webbrowser
import os

data = pd.read_csv("bundesliga_player.csv", index_col=0)

# Tekstualni stupci -> brojevi
data["foot"] = data["foot"].map({'left': 0, 'right': 1, 'both': 2})
data = pd.get_dummies(data, columns=["position"], dtype=int)

# Prijevod naziva stupaca na hrvatski
prijevod = {
    "age": "dob (godine)",
    "height": "visina (m)",
    "max_price": "najveća cijena (mil. €)",
    "foot": "jača noga (0=lijeva, 1=desna, 2=obje)",
    "price": "cijena",
    "position_Goalkeeper": "pozicija: golman",
    "position_Defender": "pozicija: obrana",
    "position_Midfield": "pozicija: vezni red",
    "position_midfield": "pozicija: vezni red",
    "position_Attack": "pozicija: napad",
}
data = data.rename(columns=prijevod)

pozicije = [c for c in data.columns if c.startswith("position_") or c.startswith("pozicija")]
znacajke = ["dob (godine)", "visina (m)", "najveća cijena (mil. €)",
            "jača noga (0=lijeva, 1=desna, 2=obje)"] + pozicije

# Uklanjanje redaka s nedostajućim vrijednostima
data = data.dropna(subset=znacajke + ["cijena"])

svojstva = data[znacajke]
rezultati = data["cijena"]

stablo = tree.DecisionTreeRegressor(max_depth=4, random_state=42)
stablo = stablo.fit(svojstva, rezultati)

# Prikaz stabla odlučivanja (izvoz u tekst, pa prijevod oznaka)
dot_data = tree.export_graphviz(
    stablo,
    out_file=None,
    feature_names=znacajke,
    filled=True,
    rounded=True,
    special_characters=True
)

for en, hr in [("squared_error", "kvadratna pogreška"),
               ("mse", "kvadratna pogreška"),
               ("samples", "uzoraka"),
               ("value", "prosječna cijena")]:
    dot_data = dot_data.replace(en, hr)

with open("test.dot", "w", encoding="utf-8") as f:
    f.write(dot_data)

subprocess.run(["dot", "-Tsvg", "test.dot", "-o", "test.svg"], check=True)

webbrowser.open('file://' + os.path.abspath('test.svg'))
