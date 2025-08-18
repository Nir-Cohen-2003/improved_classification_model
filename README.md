This is a machine learnign model aimed at detecting amphetamine derivatives using their HR-MS/MS
structure:
data_preprocessing.py - takes NIST23 or a chromatogram and converts it to the format graph builder expects
graph_builder.py - takes a polars dataframe (format will be described i nthe future) and converts it to a list of graphs
data_loader.py - holds the dataloaders used in this project (some include stuff like pulling form storage etc)
model.py - holds the GNN model
featurizers.py - holds some featurizers used for represinting the formual in a better way than as raw values.
trainer.py - a script for the trainign of a model
tuner.py - a script for hyperparameter tuning