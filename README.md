# Flight Booking Agent with RLAIF

A research prototype that trains a flight-booking assistant to ask for missing trip details and recommend itineraries grounded in a supplied flight inventory. The project explores whether **reinforcement learning from AI feedback (RLAIF)** can improve factual accuracy in multi-turn conversations.

**[Project poster](#project-poster)** · [Full report](final_project_ryadav4_sa69_vshinde.pdf) · [Pilot results](#pilot-results) · [Full PPO dashboard](baseline/rlaif_pipeline/dashboard_24th_April.png)

## How it works

1. **Supervised fine-tuning.** Fine-tune Mistral-7B with QLoRA on a [5,000-dialogue AirDialogue sample](airdialogue_sampled_5k.jsonl). Compute the training loss on the agent replies.
2. **Simulated conversations.** Gemini plays a customer with a hidden travel goal. The agent sees the flight inventory and builds a recommendation over multiple turns.
3. **Direct RLAIF with PPO.** A separate Gemini judge call scores the transcript against the inventory and the hidden goal. The PPO trainer uses that score as the episode reward.

## Pilot results

The archived PPO run contains **43 scored episodes**, **8 logged optimizer updates**, and a **mean judge score of 1.88/10**. Improvement over the supervised baseline remains unmeasured on held-out scenarios.

![Pilot PPO episode scores, five-episode rolling average, and neutral score reference line](baseline/rlaif_pipeline/training_curves_PPO_50_old.png)

*Gemini judge scores over the course of training. The red line is the five-episode rolling average.*

![Pilot PPO reward distribution with 29 episodes in the minimum reward bin](baseline/rlaif_pipeline/plots/reward_histogram.png)

*Reward distribution for the same run. Twenty-nine episodes received the minimum reward of −1.*

[PPO metrics log](baseline/rlaif_pipeline/RL_50_convo_log.json) · [Scored transcripts](baseline/rlaif_best_of_2.jsonl)

## Run training on Google Cloud

Use a billing-enabled project with A100 training quota in `us-central1` and an installed [Google Cloud CLI](https://cloud.google.com/sdk/docs/install). Use a training service account with read/write access to the data bucket. Your caller needs permission to submit Vertex AI jobs and act as that service account. Cloud Build needs write access to the Artifact Registry repository.

### 1. Configure the project and upload data

Run the cloud commands from the repository root in the same shell. Replace the project and bucket placeholders and set `TRAIN_SA` to an existing service account. Create the bucket and Docker repository once, or reuse existing resources.

```bash
gcloud auth login
PROJECT_ID="your-project-id"
REGION="us-central1"
BUCKET="your-globally-unique-bucket"
REPOSITORY="flight-rl"
TRAIN_SA="vertex-training@${PROJECT_ID}.iam.gserviceaccount.com"
DATA_BLOB="airdialogue_sampled_5k.jsonl"
SFT_PREFIX="models/sft-mistral-5k-1epoch"
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}"
SFT_IMAGE="${REGISTRY}/sft:trial"
PPO_IMAGE="${REGISTRY}/ppo:trial"
GPU="machine-type=a2-highgpu-1g,replica-count=1,accelerator-type=NVIDIA_TESLA_A100,accelerator-count=1"

gcloud services enable aiplatform.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com storage.googleapis.com secretmanager.googleapis.com \
  --project="$PROJECT_ID"
gcloud storage buckets create "gs://$BUCKET" --location="$REGION" --project="$PROJECT_ID"
gcloud artifacts repositories create "$REPOSITORY" --repository-format=docker \
  --location="$REGION" --project="$PROJECT_ID"
gcloud storage cp "$DATA_BLOB" "gs://$BUCKET/$DATA_BLOB"
```

### 2. Build and run supervised fine-tuning

Use `baseline/` as the build context. For a fresh SFT build, add `"numpy<2"` to the `RUN pip install` block that contains `transformers==4.40.2` in [Dockerfile.finetune](baseline/Dockerfile.finetune). The pinned PyTorch stack uses NumPy 1.x.

```bash
gcloud builds submit baseline --config=baseline/cloudbuild.yaml --project="$PROJECT_ID" \
  --timeout=30m --substitutions="_IMAGE=$SFT_IMAGE,_DOCKERFILE=Dockerfile.finetune"
gcloud ai custom-jobs create --display-name=flight-sft --project="$PROJECT_ID" \
  --region="$REGION" --service-account="$TRAIN_SA" \
  --worker-pool-spec="$GPU,container-image-uri=$SFT_IMAGE" \
  --args="--bucket=$BUCKET,--data_blob=$DATA_BLOB,--output_prefix=$SFT_PREFIX,--epochs=1"
```

Follow the job with `gcloud ai custom-jobs stream-logs JOB_ID --project="$PROJECT_ID" --region="$REGION"`. After it succeeds, check for the adapter with `gcloud storage ls "gs://$BUCKET/$SFT_PREFIX/"`.

### 3. Launch a PPO smoke test after Gemini migration

The archived runner uses the retired `vertexai.generative_models` module and Gemini 2.5 Flash endpoint. Migrate the simulator and judge to the [Google Gen AI SDK](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/deprecations/genai-vertexai-sdk) and select an active model before running the launch commands below. [Vertex AI release notes](https://docs.cloud.google.com/vertex-ai/docs/release-notes#April_02_2026)

Give the training account permission to call Gemini and read the `hf-token` secret. [Create the secret](https://cloud.google.com/secret-manager/docs/creating-and-accessing-secrets) with a Hugging Face read token. Set `GEMINI_MODEL` to the model ID for your migrated configuration. For a fresh run, use a bucket with the dataset and SFT adapter and an empty `rlaif/` prefix. The runner resumes from any existing checkpoint at that prefix.

```bash
GEMINI_MODEL="your-supported-model-id"
gcloud builds submit baseline --config=baseline/cloudbuild.yaml --project="$PROJECT_ID" \
  --timeout=30m --substitutions="_IMAGE=$PPO_IMAGE,_DOCKERFILE=Dockerfile.rlaif"
gcloud ai custom-jobs create --display-name=flight-ppo-smoke --project="$PROJECT_ID" \
  --region="$REGION" --service-account="$TRAIN_SA" \
  --worker-pool-spec="$GPU,container-image-uri=$PPO_IMAGE" \
  --args="--project=$PROJECT_ID,--bucket=$BUCKET,--data_blob=$DATA_BLOB,--model_prefix=$SFT_PREFIX,--gemini_version=$GEMINI_MODEL,--max_samples=5,--max_turns=5,--ppo"
```

Look for transcripts under `gs://$BUCKET/rlaif/output/` and the PPO adapter under `gs://$BUCKET/models/ppo-mistral-*/`. Check the job logs for optimizer updates before interpreting the smoke test as a training run.

## Repository guide

- [SFT trainer](baseline/fine_tune/new_train_1.py) and [PPO runner](baseline/rlaif_pipeline/rlaif_pipeline.py)
- [REINFORCE with baseline](baseline/Reinfore_baseline/) and [offline rollout samples](baseline/Offline_rl_datasets/)

## Project poster

[![University at Buffalo project poster on direct RLAIF for flight-booking dialogue with PPO and REINFORCE](docs/project-poster.png)](final_project_ryadav4_sa69_vshinde.pdf)

*Click the poster to open the full report PDF.*
