# Telecom Fraud Detection

A streaming machine learning project for detecting potentially fraudulent telecom activities using Call Detail Records (CDRs).

This project explores online machine learning, streaming feature engineering, incremental feature selection, and real-time fraud classification.

> **Project status:** Under development. The current data source is simulated. Model performance must not be interpreted as validated real-world telecom fraud detection performance.

## 1. Project Objectives

The main objectives are to:

- Generate realistic simulated telecom CDR data.
- Build a streaming data processing pipeline.
- Engineer behavioral features from call records.
- Explore online feature selection using OSFS.
- Train an incremental fraud classification model.
- Evaluate detection performance under class imbalance.
- Integrate Apache Kafka for streaming data ingestion.
- Monitor model performance as incoming data changes.

## 2. System Architecture

The following diagram represents the planned end-to-end architecture.

```text
Telecom CDR Generator
        |
        v
Kafka Producer
        |
        v
Kafka Consumer
        |
        v
Data Preprocessing
        |
        v
Feature Engineering
        |
        v
Streaming Aggregations
        |
        v
Online Feature Selection (OSFS)
        |
        v
Fraud Classification
        |
        v
Evaluation and Monitoring
```

## 3. Project Structure

```text
telecom-fraud-detection/
|
|-- src/
|   |-- telecom_fraud/
|       |-- __init__.py
|       |-- config.py
|       |-- schema.py
|       |
|       |-- data/
|       |   |-- __init__.py
|       |   |-- cdr_generator.py
|       |
|       |-- streaming/
|       |   |-- __init__.py
|       |   |-- kafka_producer.py
|       |   |-- kafka_consumer.py
|       |
|       |-- features/
|       |   |-- __init__.py
|       |   |-- preprocessing.py
|       |   |-- feature_engineering.py
|       |   |-- aggregations.py
|       |
|       |-- selection/
|       |   |-- __init__.py
|       |   |-- osfs.py
|       |
|       |-- models/
|       |   |-- __init__.py
|       |   |-- fraud_classifier.py
|       |
|       |-- evaluation/
|       |   |-- __init__.py
|       |   |-- metrics.py
|       |
|       |-- pipeline.py
|
|-- tests/
|-- notebooks/
|   |-- fraud_detection.ipynb
|
|-- configs/
|-- requirements.txt
|-- requirements-dev.txt
|-- requirements-notebook.txt
|-- .env.example
|-- .gitignore
|-- pytest.ini
|-- README.md
|-- LICENSE
```

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Data processing | NumPy, pandas |
| Online machine learning | River |
| Streaming platform | Apache Kafka |
| Feature selection | OSFS |
| Testing | pytest |
| Experimentation | Jupyter Notebook |

Technologies will be integrated and tested incrementally throughout development.

## 5. Installation

### Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd telecom-fraud-detection
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install -r requirements-dev.txt
```

### Configure environment variables

Copy the example configuration:

```powershell
Copy-Item .env.example .env
```

Edit `.env` according to your local environment.

## 6. Running Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Run a specific test module:

```bash
python -m pytest tests/test_schema.py -v
```

## 7. Data and Fraud Simulation

The project uses simulated Call Detail Records.

The initial CDR schema contains 24 fields covering:

- Subscriber and device identifiers.
- Call information and timestamps.
- Network and cell tower information.
- Billing information.
- Call forwarding information.
- A simulation-only fraud label.

The fraud label (`IS_FRAUD`) represents ground truth for training and evaluation. It must never be included in model input features.

Normal and fraudulent records will have overlapping characteristics to avoid relying on simplistic fraud rules.

The simulation is intended for experimentation and engineering validation, not as a replacement for real telecom operator data.

## 8. Evaluation Strategy

The project will use time-ordered and prequential evaluation to better reflect streaming conditions.

Evaluation will consider:

- Precision
- Recall
- F1-score
- PR-AUC
- ROC-AUC
- Confusion matrix
- False-positive rate

Because fraud is expected to be relatively rare, accuracy alone will not be treated as a sufficient performance metric.

## 9. Limitations

- The initial dataset is simulated rather than collected from a telecom operator.
- Simulated patterns cannot fully represent real fraud behavior.
- Results do not establish real-world detection effectiveness.
- Production deployment would require appropriate operator data, privacy safeguards, independent validation, and operational monitoring.

## 10. Development Roadmap

The project will be developed incrementally:

1. Project foundation and CDR schema.
2. CDR data generator.
3. Data preprocessing.
4. Feature engineering.
5. Streaming aggregations.
6. Online feature selection.
7. Incremental fraud classifier.
8. Model evaluation.
9. Kafka integration.
10. End-to-end pipeline, monitoring, and documentation.

Progress will be reflected in this README as each milestone is implemented and tested.

---

## License

This project is intended to be released under the MIT License. See the `LICENSE` file for details.
