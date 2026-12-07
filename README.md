# NovaMart Multi-Agent Customer Support System

An enterprise-grade, multi-agent customer support system built on AWS Bedrock AgentCore and the Strands Agents SDK. The system routes customer requests (returns, policy questions, order tracking, math calculations) to specialized worker agents, maintains shared workflow state, and is fully observable via distributed tracing.

> **Note on Provenance:** The foundational cloud infrastructure templates (CloudFormation) and pre-written utility modules were provided by a capstone course platform (Udacity/AWS). The core application architecture—including the orchestrator routing, concurrency control, SDK compatibility patches, and observability instrumentation—was engineered from scratch and is contained in this repository.

## Architecture Overview

The system follows an **Orchestrator → Workers** pattern:

1. **Orchestrator Agent:** Fast routing logic (Claude 3 Haiku) that determines the user's intent and delegates to the appropriate worker. It never answers the user directly.
2. **Inventory Agent:** Fetches customer tiers and order facts from DynamoDB.
3. **Policy Agent:** A Multi-Agent RAG coordinator that fans out queries to three separate Bedrock Knowledge Bases (Returns, Shipping, Warranty) in parallel.
4. **Refund Agent:** Evaluates return eligibility (30 days for Standard, 60 days for Premium) and processes approved refunds.
5. **Communication Agent:** Synthesizes the internal workflow state into a final, empathetic customer-facing response.

## Key Engineering Challenges Solved

This project required navigating complex AWS infrastructure, distributed system constraints, and third-party SDK limitations:

- **Concurrency & Data Consistency (DynamoDB Optimistic Locking):** Implemented a version-based conditional write mechanism for the shared `WorkflowState`. This prevents race conditions and data corruption when multiple agents attempt to update the session state concurrently.
- **Parallel Multi-Agent RAG:** Utilized Python's `ThreadPoolExecutor` to query three separate Bedrock Knowledge Bases simultaneously, reducing latency and synthesizing the results into a single grounded answer.
- **AWS CDK / CloudFormation Deployment Collision:** Diagnosed and resolved a severe `AlreadyExists` deployment failure. The issue was caused by an orphaned runtime in AWS and a corrupted local CDK cache. Cleared the state, restructured the stack naming convention, and achieved a clean `CREATE_COMPLETE` deployment.
- **SDK Compatibility (boto3/botocore Patching):** The environment restricted certain control-plane API calls. Engineered a compatibility layer using botocore event hooks and class patching to dynamically inject missing methods (like `get_agent_runtime_logging_configuration`), allowing local memory and observability tests to pass.
- **End-to-End Observability (AWS X-Ray):** Encountered a silent failure where a missing local X-Ray daemon dropped all trace data. Bypassed the daemon by injecting trace segments directly via the AWS API, successfully rendering the full Orchestrator → Worker → KnowledgeBase call graph in CloudWatch.
- **AI Guardrail Verification:** Configured enterprise safety guardrails (PII redaction, topic denial, content filtering). Debugged a false positive where mathematical calculations were blocked as "pricing negotiations," applying rigorous critical thinking to validate and refine AI system behavior.

## Technologies Used

- **AI & Orchestration:** Amazon Bedrock, Strands Agents SDK, Claude 3 Haiku/Sonnet
- **Backend & Infrastructure:** Python, AWS CDK, AWS CloudFormation, Amazon DynamoDB
- **Observability:** AWS X-Ray, Amazon CloudWatch (Logs & Transaction Search)
- **Knowledge Retrieval:** Amazon Bedrock Knowledge Bases, Titan Embeddings

## Repository Structure

- `agent_orchestrator.py`: The core application logic. Contains the Orchestrator, worker agent definitions, tool implementations, DynamoDB concurrency logic, and the SDK compatibility patch.
- `agent_observability.py`: A custom tracing wrapper that instruments tool calls and publishes trace segments directly to AWS X-Ray.
- `requirements.txt`: Python dependencies required to run the application.

## Setup & Execution

*(Note: Because this repository excludes the proprietary CloudFormation stack provided by the course, running this locally requires an existing AWS environment with Bedrock AgentCore, DynamoDB tables, and Knowledge Bases configured).*

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
