import marimo

__generated_with = "0.23.1"
app = marimo.App(width="full")


@app.cell
def _():
    import polars as pl
    data =pl.scan_parquet("data/processed_data/combined_library.parquet").collect()
    return data, pl


@app.cell
def _(data, pl):
    class_names = ["cillin", "floxacin", "thromycin","sulfa","prazole","statin","imatinib","afil","nazole","fentanyl",["ceph","cef"]]
    classes = {}
    for name in class_names:
        if isinstance(name, str):
            print(f"Class: {name}")
            df = data.filter(pl.col("name").str.contains(name)).unique("name")
            classes[name]=df.clone().select(["name","instrument_type","precursor_mz","ion_mode"]).sort("precursor_mz")
        elif isinstance(name, list):
            temp_dfs = []
            for subname in name:
                temp_dfs.append(data.filter(pl.col("name").str.contains(subname)).unique("name"))
            df = pl.union(temp_dfs).unique("name")
            print(f"Class: {name[0]}")
            classes[name[0]]=df.clone().select(["name","instrument_type","precursor_mz","ion_mode"]).sort("precursor_mz")
        print (f"unique compounds in this class: {df.height}")

    return (classes,)


@app.cell
def _(classes):
    classes["nazole"]
    return


if __name__ == "__main__":
    app.run()
