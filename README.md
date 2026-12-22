<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/header.svg"><img src="docs/assets/light/header.svg" alt="Customer Support RAG: answers new questions from real past support cases. 123K cleaned support pairs, 20K cases in the index, 80% of unseen questions matched." width="100%"></picture>

A support chatbot that looks up how similar problems were handled before, then writes a reply from those cases. It covers the whole path: cleaning 123K real conversations, semantic search, LLM generation, a secured REST API, monitoring, user feedback and Docker deployment.

<sub><code>Python</code> <code>FastAPI</code> <code>FAISS</code> <code>SentenceTransformers</code> <code>Pandas</code> <code>Docker</code> <code>Railway</code></sub>

[How it works](#how-it-works) · [Example](#a-real-example) · [Results](#does-the-search-work) · [Monitoring](#monitoring) · [API](#api) · [Run it](#run-it) · [Docs](#documentation)

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/pipeline.svg"><img src="docs/assets/light/pipeline.svg" alt="A question passes an API key check, is embedded, searched in FAISS and filtered at 0.60 similarity. No match: it declines without calling the LLM. Match but LLM fails: it returns the closest past answer. Match and LLM works: it writes a new reply from up to five cases." width="100%"></picture>

An LLM on its own will answer anything, including things it knows nothing about. Here the retrieval step decides first:

- **It knows when to stop.** If no past case scores at least 0.60, the bot says so and points to official support. The LLM is never called.
- **It survives LLM failures.** On a timeout, an error or an empty reply, it returns the answer from the closest past case.
- **It shows its evidence.** Every response includes the retrieved cases, their scores and the latency.
- **It avoids private data.** The model is instructed not to ask for order numbers, addresses, phone numbers or payment details.
- **It is not tied to one LLM.** Any provider with an OpenAI-compatible API works, set through environment variables.

<details>
<summary><b>The problem it solves</b></summary>

Customer support teams receive many repeated questions about orders, refunds, delivery delays, account issues, and product problems.

Manually answering these repeated questions can lead to:

* Slower first response time
* Higher support cost
* Increased agent workload
* Inconsistent support answers
* Lower customer satisfaction

The chatbot addresses this by retrieving relevant historical support cases and generating helpful answers automatically.

</details>

<details>
<summary><b>Technology stack</b></summary>

| Layer           | Tools                                               |
| --------------- | --------------------------------------------------- |
| Backend API     | FastAPI, Uvicorn                                    |
| RAG Pipeline    | Python, SentenceTransformers, FAISS                 |
| Embeddings      | `sentence-transformers/all-MiniLM-L6-v2`            |
| Vector Search   | FAISS                                               |
| LLM Integration | OpenAI-compatible chat completion API               |
| Data Processing | Pandas, NumPy                                       |
| Evaluation      | Custom BLEU-like, ROUGE-L, latency, retrieval score |
| Monitoring      | JSONL logs, `/metrics`, `/dashboard`                |
| Deployment      | Docker, Railway                                     |
| Cloud Readiness | Azure App Service documentation                     |
| MLOps           | Optional MLflow helper, re-indexing script          |

</details>

## A real example

These are actual search results from the index in this repo. Replies are shortened.

**"My package says delivered but I never received it"**

| Score | Closest past question | How support replied |
| --: | :-- | :-- |
| **0.83** | can u tell me why my package says delivered yet I haven't received? | I'm sorry to hear you can't locate your parcel! Here's a link to our Help page for this situation |
| **0.78** | Had a package scheduled for delivery today and it didn't come I'm not happy | I'm sorry your shipment hasn't arrived; what is the latest status on the order |
| **0.76** | Hello, I have not received a delivery even though it states it has been delivered! | What day was the item scheduled to be delivered? Who was the courier? |

**"What is the capital of France?"** The closest case scores only **0.47**, so the bot declines instead of guessing.

## Does the search work?

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/retrieval.svg"><img src="docs/assets/light/retrieval.svg" alt="Histogram of the closest-case similarity for 2,000 unseen questions. 80% score 0.60 or higher, 20% are declined." width="100%"></picture>

The index holds 20,000 of the 123,023 cleaned cases, so the rest can test it. On 2,000 random questions that are not in the index:

| Measure | Result |
| :-- | --: |
| Questions with a match at 0.60 or higher | **79.9%** |
| Median similarity of the closest case | **0.69** |
| Closest case is about the same topic | **66.0%** (17.5% by chance) |
| FAISS search time per question, on CPU | **under 1 ms** |

This measures the search step only, not the quality of the LLM's replies. Topics come from keyword rules, and the topic score uses the 1,547 questions whose topic is not "other". Search time excludes embedding the question and calling the LLM.

<details>
<summary><b>Results by topic</b></summary>

| Topic | Questions | Has a match | Closest case has the same topic |
| :-- | --: | --: | --: |
| Delivery and shipping | 575 | 92.2% | 77.7% |
| General support | 368 | 76.6% | 58.7% |
| Account and Prime | 236 | 88.1% | 63.6% |
| Refunds and returns | 218 | 83.9% | 65.1% |
| Devices and apps | 127 | 69.3% | 50.4% |
| Damaged or missing | 23 | 73.9% | 8.7% |
| Other | 453 | 63.8% | not scored |

Delivery questions are the largest group in the data and also match best. Damaged or missing items are the weak spot: they are only 1% of the data, and 23 questions are too few for a firm number.

Method: questions were drawn from cleaned rows after the first 20,000, skipping any text already in the index and duplicates, with seed 42. They were embedded with the same MiniLM model and searched in the committed FAISS index.

</details>

<details>
<summary><b>End-to-end evaluation script</b></summary>

`evaluate_rag.py` runs questions through the full pipeline and reports latency, retrieval and text-overlap scores:

```bash
python evaluate_rag.py --sample-size 20 --top-k 5
```

The last committed run is a smoke test, not a benchmark. It used five questions that are already in the index, which is why the top score is 1.000, and all five replies came from the fallback rather than the LLM.

| Metric                  |         Value |
| ----------------------- | ------------: |
| Sample Size             |             5 |
| Successful Evaluations  |             5 |
| Average Latency         | 0.653 seconds |
| Average Top Score       |         1.000 |
| Average Retrieved Count |          2.20 |
| BLEU-like Score         |         0.512 |
| ROUGE-L Score           |         0.821 |
| Retrieval Success Rate  |         1.000 |

Outputs: [`evaluation_details.csv`](evaluation_results/evaluation_details.csv), [`evaluation_metrics.json`](evaluation_results/evaluation_metrics.json) and [`evaluation_report.md`](evaluation_results/evaluation_report.md).

</details>

## The data

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/categories.svg"><img src="docs/assets/light/categories.svg" alt="Support pairs by topic: delivery and shipping 35,111, other 29,278, general support 22,001, refunds and returns 14,538, account and Prime 12,190, devices and apps 8,506, damaged or missing 1,399." width="100%"></picture>

The source is public customer support conversations from Twitter, filtered to AmazonHelp. Cleaning removes mentions and extra whitespace, normalises links, and leaves 123,023 of 123,561 question and answer pairs. The first 20,000 are indexed to keep the demo light.

<details>
<summary><b>Preprocessing, EDA and data files</b></summary>

The preprocessing pipeline prepares the support data for embedding and retrieval.

Main preprocessing steps:

* Load historical support conversations
* Filter AmazonHelp interactions
* Remove noise and irrelevant patterns
* Normalize URLs and support links
* Remove mentions and extra whitespace
* Create cleaned question and answer columns
* Generate support categories and metadata
* Save the processed corpus

Important files:

* `preprocessing.ipynb`
* `DEPI_PROJECT.ipynb`
* `depi_project.py`
* `processed_data/processed_amazon_support.csv`
* `docs/preprocessing_pipeline.md`

EDA was used to understand common customer support topics and support response patterns.

EDA includes:

* Common question terms
* Common answer terms
* Issue category distribution
* Text statistics
* Support topic exploration

Important files and folders:

* `eda.ipynb`
* `eda_outputs/`
* `docs/project_summary.md`

| File                                          | Description                                       |
| --------------------------------------------- | ------------------------------------------------- |
| `amazon_final_data.csv`                       | Filtered AmazonHelp support question-answer pairs |
| `processed_data/processed_amazon_support.csv` | Cleaned and processed support corpus              |
| `vector_store/metadata.csv`                   | Metadata used for retrieval                       |
| `vector_store/faiss_index.bin`                | FAISS vector index                                |

</details>

## Monitoring

<img src="docs/assets/dashboard.png" alt="Monitoring dashboard from the Railway deployment: 5 requests, 0 failed, 6.55 s average latency, 0.816 average top score, 4.75 average rating from 4 ratings." width="100%">

<sub>The dashboard on the Railway deployment during the project demo.</sub>

Every request logs its latency, number of matches and top score. Users can rate answers from 1 to 5 through `/feedback`. The dashboard and the `/metrics` endpoint read from the same logs.

<details>
<summary><b>Everything the dashboard tracks</b></summary>

* Total requests
* Successful requests
* Failed requests
* Average latency
* Average retrieved count
* Average top similarity score
* Retrieval success rate
* Feedback count
* Average rating
* Positive feedback count
* Negative feedback count
* Evaluation metrics

Monitoring components:

* `monitoring.py`
* `/metrics`
* `/dashboard`
* `/feedback`
* JSONL request logs
* JSONL feedback logs

> This dashboard is a lightweight implemented monitoring dashboard for demo and academic purposes. In production, it can be extended using Azure Application Insights, Grafana, or Power BI.

</details>

## API

| Method | Endpoint     | Auth | Description                           |
| ------ | ------------ | ---- | ------------------------------------- |
| GET    | `/`          | No   | Root service status                   |
| GET    | `/health`    | No   | Health check and pipeline status      |
| POST   | `/ask`       | Yes  | Ask the chatbot a support question    |
| POST   | `/feedback`  | Yes  | Submit user satisfaction feedback     |
| GET    | `/metrics`   | Yes  | Return monitoring metrics as JSON     |
| GET    | `/dashboard` | No   | Monitoring dashboard                  |
| GET    | `/docs`      | No   | FastAPI interactive API documentation |

Protected endpoints need an `x-api-key` header. Questions are limited to 3 to 1,000 characters and `top_k` to 1 to 10.

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "x-api-key: demo-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is my order?", "top_k": 5}'
```

<details>
<summary><b>PowerShell examples for every endpoint</b></summary>

**Ask Endpoint (PowerShell)**

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method Post `
  -Headers @{"x-api-key"="YOUR_APP_API_KEY"} `
  -ContentType "application/json" `
  -Body '{"question":"Where is my order?","top_k":5}'
```

Example response includes:

* Question
* Generated answer
* Retrieved support cases
* Latency
* Top similarity score
* Retrieved count
* Status


**Feedback Endpoint (PowerShell)**

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/feedback" `
  -Method Post `
  -Headers @{"x-api-key"="YOUR_APP_API_KEY"} `
  -ContentType "application/json" `
  -Body '{"question":"Where is my order?","answer":"Demo answer","rating":5,"comment":"Helpful"}'
```


**Metrics Endpoint (PowerShell)**

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/metrics" `
  -Headers @{"x-api-key"="YOUR_APP_API_KEY"}
```

</details>

## Run it

```bash
git clone https://github.com/karimsamer100/Customer-Support-RAG-Powered-Intelligent-Chatbot.git
cd Customer-Support-RAG-Powered-Intelligent-Chatbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Fill in `.env`, then start the API. The FAISS index is already in the repo, so there is nothing to build first.

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive API or `/dashboard` for monitoring. To see it inside a support page, open [`support_portal_demo/index.html`](support_portal_demo/index.html).

### Docker

```bash
docker build -t support-rag-chatbot .
docker run -p 8000:8000 --env-file .env support-rag-chatbot
```

<details>
<summary><b>Environment variables</b></summary>

| Variable       | Description                                                 |
| -------------- | ----------------------------------------------------------- |
| `APP_API_KEY`  | API key used to protect `/ask`, `/feedback`, and `/metrics` |
| `LLM_API_KEY`  | LLM provider API key                                        |
| `LLM_BASE_URL` | OpenAI-compatible LLM base URL                              |
| `LLM_MODEL`    | LLM model name                                              |
| `ENVIRONMENT`  | `development` or `production`                               |

Example:

```env
LLM_API_KEY=your_llm_api_key_here
LLM_BASE_URL=https://api.example.com/v1
LLM_MODEL=your_model_name_here
APP_API_KEY=demo-key
ENVIRONMENT=development
```

</details>

<details>
<summary><b>Rebuild the index</b></summary>

```bash
python build_index.py
```

or:

```bash
python refresh_index.py
```

In production this can be scheduled with cron, GitHub Actions, Azure Functions or Azure ML pipelines.

</details>

## Deployment

The API was deployed on **Railway** from this Dockerfile, with a public HTTPS endpoint, environment variables and a health check. The same container is set up for other hosts:

- **Render:** [`render.yaml`](render.yaml) is included, with `/health` as the health check path.
- **Azure App Service:** not deployed, but the steps are in the [Azure guide](docs/azure_deployment_guide.md).

<details>
<summary><b>Security</b></summary>

Implemented security:

* Protected endpoints use `x-api-key`
* Secrets are stored in environment variables
* `.env` is ignored by Git
* `.env.example` is provided safely
* Runtime logs are ignored
* API keys are not hardcoded

Important:

* Do not commit `.env`
* Do not commit real API keys
* Rotate any leaked keys
* Use Azure AD / Microsoft Entra ID for enterprise production

</details>

<details>
<summary><b>MLOps and optional MLflow tracking</b></summary>

The project includes lightweight MLOps utilities.

| Component                | File                  | Purpose                                        |
| ------------------------ | --------------------- | ---------------------------------------------- |
| Evaluation pipeline      | `evaluate_rag.py`     | Computes retrieval and generation metrics      |
| Evaluation outputs       | `evaluation_results/` | Stores metrics and reports                     |
| Monitoring helper        | `monitoring.py`       | Logs requests and feedback                     |
| Optional MLflow tracking | `mlflow_tracking.py`  | Logs evaluation metrics to MLflow if installed |
| Re-indexing script       | `refresh_index.py`    | Rebuilds the FAISS vector index                |

**Optional MLflow tracking**

```bash
python mlflow_tracking.py
```

If MLflow is installed, metrics are logged to MLflow. If not, a fallback tracking JSON is generated.

</details>

## Limits and next steps

* The current corpus mainly uses historical support conversations.
* FAQ, manual, and full knowledge base ingestion are future enhancements.
* The FAISS index uses a subset of the processed corpus for demo efficiency.
* The search is tested on unseen questions, but reply quality still needs human scoring.
* Conversation memory is not implemented.
* Azure AD is not implemented; API key authentication is used for demo security.
* Scheduled retraining is not automated yet; manual re-indexing is implemented.
* Production observability can be improved with Azure Application Insights, Grafana, or Power BI.

<details>
<summary><b>Future work</b></summary>

* Add FAQ, product manuals, and knowledge base documents
* Add conversation memory
* Add LangChain memory if required later
* Deploy on Azure App Service
* Add Azure AD / Microsoft Entra ID authentication
* Add CI/CD pipeline
* Add scheduled embedding refresh
* Add advanced monitoring with Azure Application Insights or Grafana
* Add human review workflow
* Extend the unseen-question evaluation to the generated replies
* Integrate with a real support ticket backend

</details>

<details>
<summary><b>Expected business impact</b></summary>

| KPI                    | Expected Impact                               |
| ---------------------- | --------------------------------------------- |
| First Response Time    | Faster answers for repeated support questions |
| Ticket Deflection Rate | Reduces repetitive tickets handled by agents  |
| Agent Productivity     | Allows agents to focus on complex issues      |
| Customer Satisfaction  | Improves speed and consistency of support     |
| Support Cost           | Reduces operational load through automation   |

These are the expected effects of such a system, not measured results.

</details>

## Documentation

- [Final report (PDF)](docs/Customer_Support_RAG_Final_Report.pdf)
- [Presentation (PPTX)](docs/RAG_Chatbot_Presentation.pptx)
- [Model pipeline](docs/model_pipeline.md) · [Preprocessing](docs/preprocessing_pipeline.md) · [Evaluation](docs/evaluation_report.md) · [Monitoring](docs/mlops_monitoring_plan.md) · [Security](docs/deployment_security.md) · [Portal integration](docs/support_portal_integration.md)

<details>
<summary><b>Demo resources</b></summary>

| File                                      | Purpose                    |
| ----------------------------------------- | -------------------------- |
| `docs/project_summary.md`                 | Short project explanation  |
| `docs/demo_script.md`                     | Speaking script for demo   |
| `docs/final_demo_commands.md`             | API demo commands          |
| `docs/final_submission_checklist.md`      | Final submission checklist |
| `evaluation_results/evaluation_report.md` | Model evaluation report    |
| `PRESENTATION_OUTLINE.md`                 | Slide outline              |
| `docs/business_kpi_impact.md`             | Business KPI analysis      |

</details>

<details>
<summary><b>Project milestones</b></summary>

| Milestone   | Requirement                 | Project Status                                                |
| ----------- | --------------------------- | ------------------------------------------------------------- |
| Milestone 1 | Data ingestion              | Implemented using historical AmazonHelp support conversations |
| Milestone 1 | Text preprocessing          | Implemented with cleaning and processed corpus generation     |
| Milestone 1 | EDA                         | Implemented using notebooks and EDA outputs                   |
| Milestone 1 | Processed corpus            | Available in `processed_data/`                                |
| Milestone 1 | Preprocessing documentation | Available in `docs/preprocessing_pipeline.md`                 |
| Milestone 2 | Vector store                | Implemented using FAISS                                       |
| Milestone 2 | RAG pipeline                | Implemented using SentenceTransformer + FAISS + LLM           |
| Milestone 2 | Evaluation                  | Implemented using `evaluate_rag.py` and `evaluation_results/` |
| Milestone 2 | Optimization                | Similarity threshold, top-k retrieval, fallback handling      |
| Milestone 3 | REST API                    | Implemented using FastAPI                                     |
| Milestone 3 | Workflow integration        | Demo support portal included                                  |
| Milestone 3 | Security                    | Implemented using `x-api-key` authentication                  |
| Milestone 3 | Deployment                  | Deployed on Railway; Azure deployment guide included |
| Milestone 4 | MLflow tracking             | Optional helper implemented in `mlflow_tracking.py`           |
| Milestone 4 | Monitoring dashboard        | Implemented through `/dashboard`                              |
| Milestone 4 | Accuracy/latency monitoring | Implemented through `/metrics` and evaluation reports         |
| Milestone 4 | User satisfaction tracking  | Implemented through `/feedback`                               |
| Milestone 4 | Retraining mechanism        | Manual re-indexing implemented using `refresh_index.py`       |
| Milestone 5 | Final documentation         | README and docs folder included                               |
| Milestone 5 | Demo presentation outline   | Included in `PRESENTATION_OUTLINE.md`                         |
| Milestone 5 | Business KPI impact         | Included in `docs/business_kpi_impact.md`                     |

</details>

<details>
<summary><b>Project structure</b></summary>

```text
.
├── api.py
├── rag_pipeline.py
├── llm_generator.py
├── embedder.py
├── build_index.py
├── evaluate_rag.py
├── monitoring.py
├── refresh_index.py
├── mlflow_tracking.py
├── test_retrieval.py
├── requirements.txt
├── Dockerfile
├── render.yaml
├── .env.example
├── .gitignore
├── .dockerignore
│
├── amazon_final_data.csv
├── processed_data/
│   └── processed_amazon_support.csv
│
├── vector_store/
│   ├── faiss_index.bin
│   └── metadata.csv
│
├── evaluation_results/
│   ├── evaluation_details.csv
│   ├── evaluation_metrics.json
│   └── evaluation_report.md
│
├── eda_outputs/
│   ├── issue_categories.png
│   ├── top_answer_words.png
│   └── top_question_words.png
│
├── docs/
│   ├── assets/
│   ├── Customer_Support_RAG_Final_Report.pdf
│   ├── RAG_Chatbot_Presentation.pptx
│   ├── project_summary.md
│   ├── demo_script.md
│   ├── demo_checklist.md
│   ├── final_demo_commands.md
│   ├── final_submission_checklist.md
│   ├── preprocessing_pipeline.md
│   ├── model_pipeline.md
│   ├── evaluation_report.md
│   ├── deployment_guide.md
│   ├── deployment_security.md
│   ├── azure_deployment_guide.md
│   ├── monitoring_dashboard.md
│   ├── mlops_monitoring_plan.md
│   ├── retraining_pipeline.md
│   ├── support_portal_integration.md
│   ├── business_kpi_impact.md
│   └── future_work.md
│
├── support_portal_demo/
│   └── index.html
│
├── preprocessing.ipynb
├── eda.ipynb
├── DEPI_PROJECT.ipynb
└── PRESENTATION_OUTLINE.md
```

</details>

---

<div align="center">

**Karim Samer** · Computer Engineering

*Graduation project, Digital Egypt Pioneers Initiative (DEPI)*

</div>
