Project Overview

To implement the model, a modular codebase was built in which each file is responsible for a different stage of the pipeline, 
from architecture definition through data processing and training to text generation from the trained model.
Importantly, in this project the model is not trained from scratch: it relies on pretrained GPT-2 weights learned on a large corpus,
followed by a short fine-tuning stage for demonstration and task adaptation.
