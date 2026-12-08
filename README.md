# ai-and-vis

## Task
Classification of Muffins and Chihuahua.

Tag the dataset with spurious features and try to find the tags where it struggles on. Are there tags that lead to strong predictions without even showing a Muffin/Chihuahua?

#### Note
AI suggested to not do tagging but use heuristics and metrics for analysis, so we dropped the tagging idea.

## Models
- Resnet-50 retrained for 3 epochs in its penultimate layer

## Datasets
- [samuelcortinhas muffin-vs-chihuahua-image-classification](https://www.kaggle.com/datasets/samuelcortinhas/muffin-vs-chihuahua-image-classification)

## Repository Structure

```text
├── ai-interactions/              # Logs of AI prompts, responses, and workflows
│   ├── AI_RECORD_PHASE1.md       # Phase I AI interaction log
│   └── AI_RECORD_PHASE2.md       # Phase II AI interaction log
├── data/                         # Local dataset splits and misclassified samples (Muffin vs. Chihuahua)
│   ├── fails/                    # Exported misclassified test images for quick inspection
│   ├── test/                     # Test split (gitignored)
│   └── train/                    # Training split (gitignored)
├── phase1/                       # Phase I: Error discovery & dataset/model behavior analysis
│   ├── team-ai/                  # AI-aided pair notebooks and outputs
│   └── team-human/               # Human-only pair notebooks and outputs
├── phase2/                       # Phase II: Model interpretability & representation analysis
│   ├── team_ai/                  # AI-aided pair notebooks and outputs
│   └── team-human/               # Human-only pair notebooks and outputs
├── .gitignore
├── ai_reflection_endpoint.md     # Final reflection on AI-assisted workflow (Phase II)
├── ai_reflection_midpoint.md     # Midpoint reflection on AI-assisted workflow (Phase I)
├── download_dataset.py           # Script to fetch and organize the Kaggle dataset into `data/`
├── model.pth                     # Saved fine-tuned ResNet-50 model weights
├── README.md                     # Project overview, setup instructions, and documentation
├── team-info.json                # Team metadata
└── workload.json                 # Workload per team member