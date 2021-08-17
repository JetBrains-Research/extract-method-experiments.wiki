#  Welcome to the extract-method-experiments wiki!

## Structure and usage of ML-framework

### Model
Class Model defined in `src/model.py` is the base class used in all experiments, classifier of `Model` is a `GridSearchCV` object, that uses `imblearn.pipeline` as the classifier. The pipeline itself consists of three parts: 
1. Dataset preprocessor. For example, `MinMaxScaler` from `sklearn` module. (Can be absent)
2. Dataset sampler. For example, `SMOTE` from `imblearn` module. (Can be absent)
3. Base classifier. For example, `RandomForestClassifier` from `sklearn` module. Obligatory.
 
### ModelFactory
Class ModelFactory is used to create `GridSearchCV` object for a Model from a config (see `model_settings/` for examples). In order to provide a range of arguments for GridSearch, use `;` delimiter in .ini file when defining model hyperparameters. 

### DatasetImporters
Classes TrainImporter and TestImporter are used to import train and test datasets according to config files passed to the constructors. 

Note that `TrainImporter` will automatically label passed datasets and concatenate them into one dataframe. Method `make_binary` will return set of features `X`, and set of targets `y`.

`TestImporter` will not label and concatenate datasets to one dataframe and depends on existence of manually preprocessed and labeled dataset.

### Trainer
Functions defined in `trainer.py` are used to combine all parts of the framework together and initiate the training procedure of a model, given config.
It is also used for simple testing of models classifying abilities on a given dataset. 

### Utils
Utility functions defined in `utils.py` are used for parsing config files.
