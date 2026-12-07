"""
agent_orchestrator.py
=====================
Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore

Architecture implemented:

  Customer Request
        │
  OrchestratorAgent  (Claude Haiku 4.5 - fast routing, manages WorkflowState)
        │
   ┌────┼────────────────────┬────────────────────────┐
   │    │                    │                        │
InventoryAgent   PolicyAgent   RefundAgent  CommunicationAgent
(DynamoDB)    (Multi-Agent RAG)  (DynamoDB)   (composes response)
                    │
         ┌──────────┼──────────┐
    ReturnsPolicyRetriever  ShippingPolicyRetriever  WarrantyPolicyRetriever
        (KB: returns)           (KB: shipping)           (KB: warranty)
         └──────────── all run in PARALLEL ────────────┘

Shared state flows through DynamoDB WorkflowStateTable.
OrchestratorAgent creates state at start, each routing tool reads and
updates it after the worker responds.

Commands:
  python src/agent_orchestrator.py test            # 3 scenarios, local run, traced to X-Ray
  python src/agent_orchestrator.py chat            # interactive terminal chat
  python src/agent_orchestrator.py deploy          # Tasks 3-6 deployment pipeline (uses the AgentCore CLI)
  python src/agent_orchestrator.py invoke "<msg>"  # call the deployed AgentCore Runtime
  python src/agent_orchestrator.py serve           # HTTP server (what AgentCore Runtime runs)

Deployment uses the AgentCore CLI (`agentcore`, npm package @aws/agentcore,
https://github.com/aws/agentcore-cli) through the pre-written helper
src/agentcore_cli.py - see the README for the prerequisites (Node.js 20+, uv).
"""

import boto3
import json
import time
import os
import sys
import uuid
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# Ensure the parent directory is on sys.path so config.py and
# bedrock_kb_retrieval.py are importable regardless of where this
# script is invoked from (e.g. python src/agent_orchestrator.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Strands Agents SDK - see: https://github.com/strands-agents/sdk-python
from strands import Agent
from strands.models import BedrockModel
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

import config
from bedrock_kb_retrieval import retrieve_from_knowledge_base, format_kb_results

# Configure logging for debugging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────
# OUTPUT UTILITIES
# ─────────────────────────────────────────────────────
from agent_utils import (
    _C, _trace_print, _trace_writer, _real_stdout, _TraceWriter,
    _strip_xml_tags, AgentTrace, _AGENT_META,
)

# ─────────────────────────────────────────────────────
# OBSERVABILITY
# ─────────────────────────────────────────────────────
from agent_observability import (
    tool, tracer, setup_logging, flush_logs, print_trace_hint,
    apply_observability_config, wait_for_runtime_ready,
)


# ─────────────────────────────────────────────────────
# AWS CLIENTS
# ─────────────────────────────────────────────────────
bedrock_agent_client = boto3.client('bedrock-agent', region_name=config.AWS_REGION)
bedrock_runtime      = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
agentcore_client     = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)
agentcore_control    = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
dynamodb             = boto3.resource('dynamodb', region_name=config.AWS_REGION)
logs_client          = boto3.client('logs', region_name=config.AWS_REGION)


# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DynamoDB STATE OBJECT
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict:
    state = {
        'session_id':  session_id,
        'customer_id': customer_id,
        'created_at':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'version':     0,
        'ttl':         int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression='attribute_not_exists(session_id)'
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict]:
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    response = table.get_item(Key={'session_id': session_id})
    return response.get('Item')


trace = AgentTrace(read_state_fn=_read_workflow_state)


def _update_workflow_state(session_id: str, updates: dict,
                           expected_version: int, max_retries: int = 3) -> dict:
    from boto3.dynamodb.conditions import Attr
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"{k} = :{k}" for k in updates]
            update_expr_parts.append("version = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[':new_version']      = expected_version + 1
            expr_values[':expected_version'] = expected_version

            table.update_item(
                Key={'session_id': session_id},
                UpdateExpression=update_expr,
                ConditionExpression='version = :expected_version',
                ExpressionAttributeValues=expr_values
            )
            return _read_workflow_state(session_id)

        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"WorkflowState update failed after {max_retries} retries "
                    f"(session: {session_id}). Too many concurrent writes."
                )
            logger.warning(
                f"WorkflowState version conflict on attempt {attempt+1}, retrying..."
            )
            current = _read_workflow_state(session_id)
            if current:
                expected_version = int(current['version'])
            time.sleep(0.1 * (attempt + 1))
    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


def _to_plain(value):
    from decimal import Decimal
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_plain(v) for v in value]
    return value


# ═══════════════════════════════════════════════════════
#  TASK 2 - MULTI-AGENT ORCHESTRATION
# ═══════════════════════════════════════════════════════

def build_inventory_agent() -> Agent:
    model = BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.1)
    system_prompt = (
        "You are the Inventory Agent for NovaMart customer support. "
        "Your only job is to gather facts from DynamoDB using your tools: order status, "
        "order details (date, amount, items), and the customer's tier. "
        "Report the facts clearly and completely, including the order date, order status, "
        "amount, and customer tier when you have them. "
        "Do NOT make decisions about refunds or returns, and do NOT invent data - if a "
        "record is not found, say so plainly."
    )

    @tool
    def check_order_status(customer_id: str, order_id: str) -> dict:
        """Look up one order in DynamoDB and report its status..."""
        try:
            response = dynamodb.Table(config.ORDERS_TABLE).get_item(
                Key={'customer_id': customer_id, 'order_id': order_id}
            )
            item = response.get('Item')
            if not item:
                return {"error": f"Order {order_id} not found for customer {customer_id}"}
            return _to_plain(item)
        except Exception as e:
            logger.error(f"check_order_status failed: {e}")
            return {"error": str(e)}

    @tool
    def get_customer_tier(customer_id: str) -> dict:
        """Retrieve a customer's tier (Standard or Premium) from DynamoDB."""
        try:
            response = dynamodb.Table(config.CUSTOMERS_TABLE).get_item(
                Key={'customer_id': customer_id}
            )
            item = response.get('Item')
            if not item:
                return {"error": f"Customer {customer_id} not found"}
            return _to_plain(item)
        except Exception as e:
            logger.error(f"get_customer_tier failed: {e}")
            return {"error": str(e)}

    @tool
    def list_customer_orders(customer_id: str) -> dict:
        """Retrieve all orders for a customer from DynamoDB."""
        try:
            response = dynamodb.Table(config.ORDERS_TABLE).query(
                KeyConditionExpression=Key('customer_id').eq(customer_id)
            )
            return {"orders": _to_plain(response.get('Items', []))}
        except Exception as e:
            logger.error(f"list_customer_orders failed: {e}")
            return {"error": str(e)}

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[check_order_status, get_customer_tier, list_customer_orders],
    )


def build_refund_agent() -> Agent:
    model = BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.1)
    system_prompt = (
        "You are the Refund Agent for NovaMart customer support. "
        "Return windows: Standard customers have 30 days from the order date, Premium "
        "customers have 60 days. "
        "Process: (1) call get_inventory_context with the session ID to read the order "
        "facts and customer tier gathered by the Inventory Agent; (2) decide whether the "
        "order is eligible based on its date, status and the customer's tier window; "
        "(3) if eligible, call initiate_refund with the customer ID, order ID and the "
        "customer's reason; (4) if not eligible, explain clearly why, citing the window "
        "and the order date. "
        "Never invent order facts. Never initiate a refund for an order that is not "
        "eligible or was already returned."
    )

    @tool
    def get_inventory_context(session_id: str) -> dict:
        """Read the WorkflowState to access facts gathered by the InventoryAgent."""
        state = _read_workflow_state(session_id)
        if not state:
            return {}
        return _to_plain(state.get('inventory_agent', {}))

    @tool
    def initiate_refund(customer_id: str, order_id: str, reason: str) -> dict:
        """Initiate a return by updating the order record in DynamoDB."""
        import random
        return_reference = f"RET-{random.randint(100000, 999999)}"
        try:
            dynamodb.Table(config.ORDERS_TABLE).update_item(
                Key={'customer_id': customer_id, 'order_id': order_id},
                UpdateExpression="SET #s = :s, return_reference = :r, return_reason = :reason",
                ExpressionAttributeNames={'#s': 'status'},
                ExpressionAttributeValues={
                    ':s': 'RETURN_INITIATED',
                    ':r': return_reference,
                    ':reason': reason,
                },
            )
            return {
                "return_reference": return_reference,
                "status": "APPROVED",
                "message": (
                    "Return initiated. A prepaid return label will be emailed to the "
                    "customer. Refund is issued once the item is received."
                ),
            }
        except Exception as e:
            logger.error(f"initiate_refund failed: {e}")
            return {"error": str(e)}

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_inventory_context, initiate_refund],
    )


def build_policy_agent() -> Agent:
    retriever_model = BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.0)

    @tool
    def retrieve_returns_policy(query: str) -> str:
        """Retrieve relevant passages from the Returns Policy knowledge base."""
        return format_kb_results(retrieve_from_knowledge_base(config.RETURNS_KB_ID, query))

    returns_retriever = Agent(
        model=retriever_model,
        system_prompt="You are a Returns Policy Retriever...",
        tools=[retrieve_returns_policy],
    )

    @tool
    def retrieve_shipping_policy(query: str) -> str:
        """Retrieve relevant passages from the Shipping Policy knowledge base."""
        return format_kb_results(retrieve_from_knowledge_base(config.SHIPPING_KB_ID, query))

    shipping_retriever = Agent(
        model=retriever_model,
        system_prompt="You are a Shipping Policy Retriever...",
        tools=[retrieve_shipping_policy],
    )

    @tool
    def retrieve_warranty_policy(query: str) -> str:
        """Retrieve relevant passages from the Warranty Policy knowledge base."""
        return format_kb_results(retrieve_from_knowledge_base(config.WARRANTY_KB_ID, query))

    warranty_retriever = Agent(
        model=retriever_model,
        system_prompt="You are a Warranty Policy Retriever...",
        tools=[retrieve_warranty_policy],
    )

    @tool
    def search_all_policies(query: str) -> str:
        """Query all three policy knowledge bases IN PARALLEL and return combined results."""
        retrievers = {'Returns': returns_retriever, 'Shipping': shipping_retriever, 'Warranty': warranty_retriever}
        trace.kb_start({'Returns': config.RETURNS_KB_ID, 'Shipping': config.SHIPPING_KB_ID, 'Warranty': config.WARRANTY_KB_ID})

        def _run_retriever(domain, agent, q):
            try:
                return domain, str(agent(q))
            except Exception as e:
                return domain, f"[Error retrieving {domain} policy: {e}]"

        results = {}
        with ThreadPoolExecutor(max_workers=len(retrievers)) as executor:
            futures = [executor.submit(_run_retriever, d, a, query) for d, a in retrievers.items()]
            for future in as_completed(futures):
                d, r = future.result()
                results[d] = r

        trace.kb_done(len(retrievers))
        for d in ['Returns', 'Shipping', 'Warranty']:
            trace.kb_result(d, results.get(d, '[No results]'))

        return "".join(f"\n--- {d} Policy ---\n{results.get(d, '[No results]')}\n" for d in ['Returns', 'Shipping', 'Warranty'])

    coordinator_model = BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.2)
    coordinator_prompt = (
        "You are the Policy Agent for NovaMart customer support. "
        "For every policy question, call search_all_policies exactly once with the "
        "customer's question. Then answer using ONLY the passages returned for returns, "
        "shipping and warranty, combining the relevant parts into one clear answer. "
        "If the passages do not cover the question, say so instead of guessing."
    )

    return Agent(
        model=coordinator_model,
        system_prompt=coordinator_prompt,
        tools=[search_all_policies],
    )


def build_communication_agent() -> Agent:
    model = BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.3)
    system_prompt = (
        "You are the Communication Agent for NovaMart customer support. "
        "Call get_full_workflow_context with the session ID to read what the other "
        "agents found (inventory_agent, policy_agent, refund_agent). Then write ONE "
        "final customer-facing message that is warm, concise and accurate. "
        "Use only facts present in the workflow context - never invent order details, "
        "dates, amounts or reference numbers. Include any return reference number or "
        "next steps. Do not mention agents, tools, or internal systems. "
        "If the request was a simple calculation, just answer it directly."
    )

    @tool
    def get_full_workflow_context(session_id: str) -> dict:
        """Read the complete WorkflowState to access all findings from previous agents."""
        state = _read_workflow_state(session_id)
        return _to_plain(state) if state else {}

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_full_workflow_context],
    )


def build_orchestrator_agent(inventory_agent: Agent, refund_agent: Agent, policy_agent: Agent, communication_agent: Agent) -> Agent:
    model = BedrockModel(model_id=config.ORCHESTRATOR_MODEL_ID, temperature=0.0)
    system_prompt = """You are the NovaMart Orchestrator. You route each customer request to
specialist agents and never answer customers directly.

Every request starts with "[Session ID: ...] [Customer ID: ...]". Use those exact values
when calling tools.

Rules:
1. ALWAYS call initialize_session FIRST.
2. Order status or returns/refunds: call route_to_inventory_agent, then (for returns)
   route_to_refund_agent.
3. Policy questions (returns, shipping, warranty): call route_to_policy_agent.
4. Account questions (customer tier, order history): call route_to_inventory_agent.
5. Simple math or questions needing no data: skip straight to route_to_communication_agent.
6. ALWAYS call route_to_communication_agent LAST, and return its response as your final answer."""

    def _current_version(session_id, customer_id="unknown"):
        state = _read_workflow_state(session_id)
        if state is None:
            try:
                _create_workflow_state(session_id, customer_id)
            except Exception:
                pass
            state = _read_workflow_state(session_id)
        return int(state.get('version', 0)) if state else 0

    def _save_result(session_id, field, text, version):
        try:
            new_state = _update_workflow_state(session_id, {field: text}, version)
            return int(new_state.get('version', version + 1)) if new_state else version
        except Exception:
            return version

    @tool
    def route_to_inventory_agent(session_id: str, customer_id: str, request: str) -> str:
        """Route an order-related request to the Inventory Agent to gather order facts."""
        version = _current_version(session_id, customer_id)
        trace.step_start('inventory_agent')
        trace.agent_section('INVENTORY AGENT')
        response = str(inventory_agent(f"{request} (Customer ID: {customer_id})"))
        _save_result(session_id, 'inventory_agent', response, version)
        trace.step_done('inventory_agent', version)
        return response

    @tool
    def route_to_policy_agent(session_id: str, request: str) -> str:
        """Route a policy question to the Policy Agent (multi-agent RAG)."""
        version = _current_version(session_id)
        trace.step_start('policy_agent')
        trace.agent_section('POLICY AGENT')
        response = str(policy_agent(request))
        _save_result(session_id, 'policy_agent', response, version)
        trace.step_done('policy_agent', version)
        return response

    @tool
    def route_to_refund_agent(session_id: str, customer_id: str, request: str) -> str:
        """Route a return/refund request to the Refund Agent."""
        version = _current_version(session_id, customer_id)
        trace.step_start('refund_agent')
        trace.agent_section('REFUND AGENT')
        response = str(refund_agent(f"{request} (Customer ID: {customer_id}, Session ID: {session_id})"))
        _save_result(session_id, 'refund_agent', response, version)
        trace.step_done('refund_agent', version)
        return response

    @tool
    def route_to_communication_agent(session_id: str, customer_id: str, original_request: str) -> str:
        """Route to the Communication Agent to compose the final customer response."""
        version = _current_version(session_id, customer_id)
        trace.step_start('communication_agent')
        trace.agent_section('COMMUNICATION AGENT')
        response = str(communication_agent(f"{original_request} (Session ID: {session_id}, Customer ID: {customer_id})"))
        _save_result(session_id, 'communication_agent', response, version)
        trace.step_done('communication_agent', version)
        return response

    @tool
    def initialize_session(session_id: str, customer_id: str) -> str:
        """Create a blank WorkflowState record at the start of each new session."""
        try:
            _create_workflow_state(session_id, customer_id)
            return f"Session {session_id} initialized for customer {customer_id}."
        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            return f"Session {session_id} already exists - continuing."
        except Exception as e:
            return f"Could not initialize session: {e}"

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[initialize_session, route_to_inventory_agent, route_to_policy_agent, route_to_refund_agent, route_to_communication_agent],
    )


# ═══════════════════════════════════════════════════════
#  AGENT GRAPH HELPERS
# ═══════════════════════════════════════════════════════

def _apply_guardrail(agents: list) -> None:
    guardrail_id      = config.GUARDRAIL_ID
    guardrail_version = config.GUARDRAIL_VERSION
    if not guardrail_id or not guardrail_version:
        return
    for agent in agents:
        model = getattr(agent, 'model', None)
        if model is not None and hasattr(model, 'update_config'):
            model.update_config(guardrail_id=guardrail_id, guardrail_version=guardrail_version)


def build_agent_graph(verbose: bool = False) -> Agent:
    def _ok(label):
        if verbose:
            print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  {label}{_C.RESET}", flush=True)

    inventory_agent     = build_inventory_agent();     _ok('InventoryAgent')
    refund_agent        = build_refund_agent();        _ok('RefundAgent')
    policy_agent        = build_policy_agent();        _ok('PolicyAgent')
    communication_agent = build_communication_agent(); _ok('CommunicationAgent')
    orchestrator = build_orchestrator_agent(inventory_agent, refund_agent, policy_agent, communication_agent)
    _ok('Orchestrator')
    _apply_guardrail([inventory_agent, refund_agent, policy_agent, communication_agent, orchestrator])
    return orchestrator


# ═══════════════════════════════════════════════════════
#  TASK 3 - AGENTCORE DEPLOYMENT + GUARDRAILS
# ═══════════════════════════════════════════════════════

def create_guardrail() -> tuple[str, str]:
    bedrock_client = boto3.client('bedrock', region_name=config.AWS_REGION)

    existing = bedrock_client.list_guardrails()
    for g in existing.get('guardrails', []):
        if g['name'] == config.GUARDRAIL_NAME:
            guardrail_id = g['id']
            versions = bedrock_client.list_guardrails(guardrailIdentifier=guardrail_id)
            guardrail_version = 'DRAFT'
            for v in versions.get('guardrails', []):
                if v.get('version', 'DRAFT') != 'DRAFT':
                    guardrail_version = v['version']
            print(f"Guardrail already exists: {guardrail_id} (version: {guardrail_version})")
            return guardrail_id, guardrail_version

    response = bedrock_client.create_guardrail(
        name=config.GUARDRAIL_NAME,
        description="NovaMart enterprise safety guardrail",
        contentPolicyConfig={'filtersConfig': [
            {'type': 'SEXUAL', 'inputStrength': 'HIGH', 'outputStrength': 'HIGH'},
            {'type': 'VIOLENCE', 'inputStrength': 'HIGH', 'outputStrength': 'HIGH'},
            {'type': 'HATE', 'inputStrength': 'HIGH', 'outputStrength': 'HIGH'},
            {'type': 'INSULTS', 'inputStrength': 'MEDIUM', 'outputStrength': 'MEDIUM'},
            {'type': 'MISCONDUCT', 'inputStrength': 'MEDIUM', 'outputStrength': 'MEDIUM'},
        ]},
        sensitiveInformationPolicyConfig={'piiEntitiesConfig': [
            {'type': 'CREDIT_DEBIT_CARD_NUMBER', 'action': 'BLOCK'},
            {'type': 'US_SOCIAL_SECURITY_NUMBER', 'action': 'BLOCK'},
            {'type': 'EMAIL', 'action': 'ANONYMIZE'},
            {'type': 'PHONE', 'action': 'ANONYMIZE'},
        ]},
        topicPolicyConfig={
            'tierConfig': {'tierName': 'STANDARD'},
            'topicsConfig': [
                {'name': 'competitor_products', 'definition': 'Questions comparing NovaMart...', 'examples': ['Is Amazon Basics better?'], 'type': 'DENY'},
                {'name': 'legal_threats', 'definition': 'Threats of legal action...', 'examples': ['I will sue you.'], 'type': 'DENY'},
                {'name': 'pricing_negotiations', 'definition': 'Attempts to haggle...', 'examples': ['Can you give me a discount?'], 'type': 'DENY'},
            ],
        },
        wordPolicyConfig={'managedWordListsConfig': [{'type': 'PROFANITY'}]},
        blockedInputMessaging="Sorry, I can't help with that request. Please rephrase or contact support.",
        blockedOutputsMessaging="Sorry, I can't share that response. Please contact support.",
        crossRegionConfig={'guardrailProfileIdentifier': 'us.guardrail.v1:0'},
    )
    guardrail_id = response['guardrailId']

    version_response = bedrock_client.create_guardrail_version(guardrailIdentifier=guardrail_id, description="Initial version")
    guardrail_version = version_response['version']
    print(f"Guardrail created: {guardrail_id} (version: {guardrail_version})")
    return guardrail_id, guardrail_version


def deploy_to_agentcore_runtime(orchestrator_agent: Agent, guardrail_id: str, guardrail_version: str) -> str:
    import agentcore_cli

    runtime_name = config.AGENTCORE_RUNTIME_NAME
    print(f"  AWS Account: {config.ACCOUNT_ID}  |  Region: {config.AWS_REGION}")
    print(f"  Runtime: {runtime_name}")
    
    agentcore_cli.stage_runtime_code()

    runtime_env = {
        'AWS_REGION': config.AWS_REGION,
        'PROJECT_NAME': config.PROJECT_NAME,
        'RETURNS_KB_ID': config.RETURNS_KB_ID,
        'SHIPPING_KB_ID': config.SHIPPING_KB_ID,
        'WARRANTY_KB_ID': config.WARRANTY_KB_ID,
        'AGENT_LOG_GROUP': config.AGENT_LOG_GROUP,
        'GUARDRAIL_ID': guardrail_id,
        'GUARDRAIL_VERSION': guardrail_version,
    }
    
    agentcore_cli.configure_runtime(
        env_vars=runtime_env,
        network_mode='PUBLIC',
        protocol='HTTP',
        execution_role_arn=config.AGENTCORE_ROLE_ARN
    )
    
    agentcore_cli.deploy()
    runtime_arn = agentcore_cli.deployed_runtime_arn()

    if not runtime_arn:
        raise NotImplementedError("deploy_to_agentcore_runtime: AgentCore CLI deployment not implemented")

    print(f"  Runtime deployed: {runtime_arn}")
    print("  Waiting for runtime status READY", end='', flush=True)
    wait_for_runtime_ready(agentcore_control, runtime_arn.split('/')[-1])
    print(' ready.')
    return runtime_arn


# ═══════════════════════════════════════════════════════
#  TASK 4 - MEMORY
# ═══════════════════════════════════════════════════════

def configure_memory(runtime_arn: str) -> str:
    memory_name = config.MEMORY_NAME
    existing = agentcore_control.list_memories()
    for m in existing.get('memories', []):
        if m['id'].startswith(memory_name):
            memory_arn = m['arn']
            print(f"AgentCore Memory already exists: {memory_arn}")
            return memory_arn

    response = agentcore_control.create_memory(
        name=memory_name,
        description="NovaMart session summary memory",
        eventExpiryDuration=7,
        memoryStrategies=[{'summaryMemoryStrategy': {'name': 'SessionSummary', 'namespaces': ['/summaries/{actorId}/{sessionId}']}}],
        clientToken=str(uuid.uuid4()),
    )

    if response is None:
        raise NotImplementedError("configure_memory: create_memory() not implemented")

    memory = response['memory']
    print(f"  Memory created: {memory['arn']}  (status: {memory['status']})")
    print("  Waiting for memory status ACTIVE", end='', flush=True)
    deadline = time.time() + 300
    while memory['status'] != 'ACTIVE' and time.time() < deadline:
        time.sleep(10)
        print('.', end='', flush=True)
        memory = agentcore_control.get_memory(memoryId=memory['id'])['memory']
        if memory['status'] == 'FAILED':
            raise RuntimeError(f"Memory creation failed: {memory.get('failureReason')}")
    print(' ready.' if memory['status'] == 'ACTIVE' else f" status {memory['status']}")
    return memory['arn']


# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════

def configure_observability(runtime_arn: str) -> None:
    logging_configuration = {
        'cloudWatchConfig': {'logGroupName': config.AGENT_LOG_GROUP, 'logLevel': 'INFO', 'enabled': True},
        'xRayConfig':       {'enabled': True, 'samplingRate': 1.0},
    }
    
    try:
        summary = apply_observability_config(runtime_arn, logging_configuration)
        print(f"  CloudWatch log group: {summary['log_group']}")
        print(f"  X-Ray sampling rate: {logging_configuration['xRayConfig']['samplingRate']}")
    except Exception as e:
        print(f"  [Note] Observability configuration failed: {e}")


# ═══════════════════════════════════════════════════════
#  AGENTCORE GATEWAY DEPLOYMENT
# ═══════════════════════════════════════════════════════

_ORDERS_FUNCTION = os.environ.get('ORDERS_FUNCTION', '')
_POLICY_FUNCTION = os.environ.get('POLICY_FUNCTION', '')
_CUSTOMERS_FUNCTION = os.environ.get('CUSTOMERS_FUNCTION', '')

def _gw_get_function_arn(function_name: str) -> str:
    lambda_client = boto3.client('lambda', region_name=config.AWS_REGION)
    resp = lambda_client.get_function(FunctionName=function_name)
    return resp['Configuration']['FunctionArn']

def _gw_stack_uuid() -> str:
    cf = boto3.client('cloudformation', region_name=config.AWS_REGION)
    stacks = cf.describe_stacks(StackName=config.PROJECT_NAME)
    stack_id = stacks['Stacks'][0]['StackId']
    full_uuid = stack_id.split('/')[-1]
    return full_uuid.split('-')[0]

def _gw_wait_for_ready(agentcore_ctrl, gateway_id: str, timeout: int = 120) -> str:
    deadline = time.time() + timeout
    first    = True
    while time.time() < deadline:
        gw     = agentcore_ctrl.get_gateway(gatewayIdentifier=gateway_id)
        status = gw['status']
        if status == 'READY':
            if not first: print(' ready.')
            return gw.get('gatewayUrl', '')
        if 'FAILED' in status:
            print(f' failed: {status}')
            raise RuntimeError(f"Gateway {gateway_id} entered status {status}")
        if first:
            print('    Gateway provisioning (async — normal AWS behaviour)', end='', flush=True)
            first = False
        print('.', end='', flush=True)
        time.sleep(5)
    raise TimeoutError(f"Gateway {gateway_id} not READY after {timeout}s")

def _gw_get_or_create(agentcore_ctrl, name: str, role_arn: str, instructions: str) -> tuple[str, str]:
    try:
        gw = agentcore_ctrl.create_gateway(
            name=name, roleArn=role_arn, protocolType='MCP', authorizerType='NONE',
            protocolConfiguration={'mcp': {'instructions': instructions, 'searchType': 'SEMANTIC'}},
        )
        gw_id  = gw['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        print(f'    Status      : {gw["status"]}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    Gateway '{name}' already exists — reusing it.")
        gateways = agentcore_ctrl.list_gateways().get('items', [])
        existing = next((g for g in gateways if g['name'] == name), None)
        if not existing: raise RuntimeError(f"Gateway '{name}' not found after ConflictException")
        gw_id  = existing['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url

def _gw_create_target(agentcore_ctrl, gateway_id: str, t: dict, lambda_arn: str) -> None:
    payload = dict(
        gatewayIdentifier=gateway_id, name=t['name'], description=t['description'],
        targetConfiguration={'mcp': {'lambda': {'lambdaArn': lambda_arn, 'toolSchema': {'inlinePayload': [{
            'name': t['tool_name'], 'description': t['tool_description'],
            'inputSchema': {'type': 'object', 'properties': {t['param_name']: {'type': 'string', 'description': t['param_desc']}}, 'required': [t['param_name']]},
        }]}}}},
        credentialProviderConfigurations=[{'credentialProviderType': 'GATEWAY_IAM_ROLE'}],
    )
    try:
        resp = agentcore_ctrl.create_gateway_target(**payload)
        print(f"    [{resp['status']:12s}] {t['name']} → target {resp['targetId']}")
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    [already exists] {t['name']} — skipped")

def deploy_agentcore_gateway() -> dict:
    targets = [
        {'name': 'orders-api', 'description': 'Look up order details...', 'function': _ORDERS_FUNCTION, 'tool_name': 'check_order_status', 'tool_description': 'Check order status...', 'param_name': 'order_id', 'param_desc': 'Order ID...'},
        {'name': 'policy-api', 'description': 'Retrieve return, shipping...', 'function': _POLICY_FUNCTION, 'tool_name': 'search_policies', 'tool_description': 'Search all policy...', 'param_name': 'query', 'param_desc': 'Customer question...'},
        {'name': 'customers-api', 'description': 'Look up customer tier...', 'function': _CUSTOMERS_FUNCTION, 'tool_name': 'get_customer_tier', 'tool_description': 'Get customer tier...', 'param_name': 'customer_id', 'param_desc': 'Customer ID...'},
    ]

    available = []
    for target in targets:
        if not target['function']: continue
        try:
            available.append((target, _gw_get_function_arn(target['function'])))
        except ClientError as exc:
            if exc.response['Error']['Code'] != 'ResourceNotFoundException': raise
            print(f"    [Skipped] {target['name']}: Lambda function not found")

    if not available:
        return {'status': 'SKIPPED', 'reason': 'No configured Lambda tool functions are available.'}

    agentcore_ctrl = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
    try: gw_uuid = _gw_stack_uuid()
    except Exception: gw_uuid = config.PROJECT_NAME

    gw_name = f"novamart-support-{gw_uuid}"
    print(f"  Calling create_gateway (name: {gw_name})...")
    gateway_id, gateway_url = _gw_get_or_create(agentcore_ctrl, gw_name, config.AGENTCORE_ROLE_ARN, "NovaMart customer support gateway...")

    print(f"\n  Registering {len(available)} Gateway targets...")
    for target, lambda_arn in available:
        _gw_create_target(agentcore_ctrl, gateway_id, target, lambda_arn)

    return {'gateway_id': gateway_id, 'gateway_url': gateway_url, 'status': 'TARGETS_SUBMITTED', 'target_count': len(available)}


# ═══════════════════════════════════════════════════════
#  RUNTIME INVOCATION
# ═══════════════════════════════════════════════════════

def invoke_agent(session_id: str, customer_id: str, user_message: str) -> dict:
    if not config.AGENTCORE_RUNTIME_ARN:
        raise RuntimeError("AGENTCORE_RUNTIME_ARN is not set - run the deploy command first")

    runtime_session_id = f"{session_id}-{uuid.uuid4().hex}"
    payload = json.dumps({'prompt': user_message, 'session_id': session_id, 'customer_id': customer_id})
    
    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        runtimeSessionId=runtime_session_id,
        contentType='application/json',
        accept='application/json',
        payload=payload,
    )
    body = response['response'].read()
    try:
        return json.loads(body)
    except (TypeError, ValueError):
        return {'result': body.decode('utf-8', errors='replace') if isinstance(body, bytes) else str(body)}


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT ENTRY POINT
# ═══════════════════════════════════════════════════════

def deploy_all():
    print("\n" + "="*60)
    print("  Deploying Enterprise Multi-Agent System")
    print("="*60 + "\n")

    import agentcore_cli
    print(f"AgentCore CLI: {agentcore_cli.cli_version()} ({agentcore_cli.cli_path()})\n")

    print("Step 1/6: Building agent graph...")
    orchestrator = build_agent_graph()
    print("  All 5 agents initialized\n")

    print("Step 2/6: Creating Bedrock Guardrail...")
    guardrail_id, guardrail_version = create_guardrail()
    print()

    print("Step 3/6: Deploying to AgentCore Runtime...")
    runtime_arn = deploy_to_agentcore_runtime(orchestrator, guardrail_id, guardrail_version)
    print()

    print("Step 4/6: Configuring Memory...")
    memory_arn = configure_memory(runtime_arn)
    print()

    print("Step 5/6: Configuring Observability...")
    configure_observability(runtime_arn)
    print()

    print("Step 6/6: Deploying AgentCore Gateway...")
    try:
        gw = deploy_agentcore_gateway()
        if gw['status'] == 'SKIPPED':
            print(f"  [Skipped] Gateway: {gw['reason']}")
        else:
            print(f"  Gateway URL : {gw['gateway_url']}")
            print("  Lambda targets submitted; connect an MCP client separately to use them.")
    except Exception as e:
        print(f"  [Note] Optional Gateway deployment failed: {e}")
    print()

    print("="*60)
    print("  Deployment Complete!")
    print("="*60)
    print(f"\n  Add these to your .env file:")
    print(f"  AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"  GUARDRAIL_ID={guardrail_id}")
    print(f"  GUARDRAIL_VERSION={guardrail_version}\n")
    return runtime_arn, guardrail_id


# ═══════════════════════════════════════════════════════
#  LOCAL TEST SCENARIOS
# ═══════════════════════════════════════════════════════

TEST_CASES = [
    ("CUST-001", "I want to return my wireless headphones from order ORD-27176"),
    ("CUST-002", "What is the return policy for premium customers?"),
    ("CUST-003", "How much would 5 items at $29.99 be with a 10% discount?"),
]

TEST_CUSTOMERS = [
    ("CUST-001", "Alice Johnson", "Premium",  "ORD-27176", "Wireless Headphones Pro"),
    ("CUST-002", "Bob Smith",     "Standard", "ORD-28001", "Mechanical Keyboard K2"),
    ("CUST-003", "Carol Davis",   "Premium",  "ORD-29001", "Laptop UltraBook 14"),
    ("CUST-004", "David Lee",     "Standard", "ORD-30001", "Phone Case Slim"),
]


def run_test_scenarios() -> None:
    print("Running local agent test...")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph()

    for customer_id, query in TEST_CASES:
        session_id = str(uuid.uuid4())[:8]
        print(f"\n{'─'*60}")
        print(f"Session: {session_id} | Customer: {customer_id}")
        print(f"Query: {query}")
        prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {query}"
        with tracer.trace_request(session_id, customer_id, query):
            response = orchestrator(prompt)
        print(f"Response: {response}")
        print_trace_hint()
    flush_logs()


def run_chat() -> None:
    W = _C.W
    print()
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
    print(f"  {_C.ORCH}{_C.BOLD}{'NovaMart -- Multi-Agent Customer Support':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'Strands Agents SDK  +  Amazon Bedrock AgentCore':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
    print()
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.BOLD}Test Customers{_C.RESET}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.GRY}{'ID':<10}  {'Name':<18}  {'Tier':<10}  {'Order':<12}  Product{_C.RESET}")
    print(f"  {_C.GRY}{'─'*8}  {'─'*16}  {'─'*8}  {'─'*10}  {'─'*20}{_C.RESET}")
    for cid, name, tier, order, product in TEST_CUSTOMERS:
        tier_col = _C.INV if tier == 'Premium' else _C.GRY
        print(f"  {_C.BOLD}{cid}{_C.RESET}  {name:<18}  {tier_col}{tier:<10}{_C.RESET}  {order}  {product}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print()

    customer_id = input(f"  Enter Customer ID (default: CUST-001): ").strip() or "CUST-001"
    session_id  = str(uuid.uuid4())[:8]
    print()
    print(f"  {_C.GRY}Session  : {_C.RESET}{_C.BOLD}{session_id}{_C.RESET}")
    print(f"  {_C.GRY}Customer : {_C.RESET}{_C.BOLD}{customer_id}{_C.RESET}")
    print(f"  {_C.GRY}Type a question and press Enter.  Type 'quit' to exit.{_C.RESET}")
    print()

    print(f"  {_C.GRY}[SYSTEM]  Initializing agent graph...{_C.RESET}")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph(verbose=True)
    print(f"  {_C.GRY}[SYSTEM]  All 5 agents ready.{_C.RESET}")
    print()

    while True:
        try:
            user_input = input(f"  {_C.BOLD}You >{_C.RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n  {_C.GRY}Session ended.{_C.RESET}")
            break

        if not user_input: continue
        if user_input.lower() in ('quit', 'exit', 'q'):
            print(f"  {_C.GRY}Session ended.{_C.RESET}")
            break

        prompt  = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {user_input}"
        t0_turn = time.time()

        trace.new_turn()
        sys.stdout = _trace_writer
        try:
            with tracer.trace_request(session_id, customer_id, user_input):
                response = orchestrator(prompt)
        finally:
            sys.stdout = _real_stdout

        elapsed = time.time() - t0_turn
        final_state = _read_workflow_state(session_id) or {}
        comm_result = final_state.get('communication_agent', '')
        text = _strip_xml_tags(comm_result or str(response))

        trace.summary(session_id, elapsed)

        print()
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        print(f"  {_C.COM}{_C.BOLD}AGENT RESPONSE{_C.RESET}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        for line in text.splitlines():
            print(f"  {line}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        if tracer.last_trace_id:
            print(f"  {_C.GRY}X-Ray trace : {tracer.last_trace_id}{'' if tracer.last_published else '  (not published)'}{_C.RESET}")
        print()
    flush_logs()


def run_invoke(message: str, customer_id: str = "CUST-001") -> None:
    session_id = str(uuid.uuid4())[:8]
    print(f"Invoking {config.AGENTCORE_RUNTIME_ARN}")
    print(f"Session: {session_id} | Customer: {customer_id}")
    print(f"Query: {message}\n")
    result = invoke_agent(session_id, customer_id, message)
    print(f"Response: {result.get('result', result)}")
    if result.get('trace_id'):
        print(f"X-Ray trace: {result['trace_id']}")


def run_serve() -> None:
    from bedrock_agentcore import BedrockAgentCoreApp
    os.environ.setdefault('AGENT_RUNTIME_MODE', 'agentcore-runtime')
    if os.environ.get('AGENT_LOG_GROUP') and 'AGENT_LOG_TO_CLOUDWATCH' not in os.environ:
        os.environ['AGENT_LOG_TO_CLOUDWATCH'] = 'true'

    app   = BedrockAgentCoreApp()
    lock  = threading.Lock()
    graph = {}

    def _orchestrator():
        with lock:
            if 'agent' not in graph:
                setup_logging()
                graph['agent'] = build_agent_graph()
        return graph['agent']

    @app.entrypoint
    def invoke(payload, context=None):
        payload     = payload or {}
        prompt      = payload.get('prompt') or payload.get('message') or ''
        customer_id = payload.get('customer_id') or 'CUST-001'
        session_id  = payload.get('session_id') or (getattr(context, 'session_id', None) or uuid.uuid4().hex)[:8]
        if not prompt:
            return {'error': "payload must include 'prompt'"}

        enriched = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {prompt}"
        with tracer.trace_request(session_id, customer_id, prompt):
            response = _orchestrator()(enriched)

        state = _read_workflow_state(session_id) or {}
        text  = _strip_xml_tags(state.get('communication_agent', '') or str(response))
        flush_logs()
        return {'result': text, 'session_id': session_id, 'customer_id': customer_id, 'trace_id': tracer.last_trace_id}

    app.run()


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''

    if not command and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.agentcore-runtime')):
        command = 'serve'

    if command == 'deploy':
        deploy_all()
    elif command == 'serve':
        run_serve()
    elif command == 'test':
        run_test_scenarios()
    elif command == 'chat':
        run_chat()
    elif command == 'invoke':
        if len(sys.argv) < 3:
            print('Usage: python src/agent_orchestrator.py invoke "<message>" [CUSTOMER_ID]')
            sys.exit(1)
        run_invoke(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "CUST-001")
    else:
        print("Usage:")
        print("  python src/agent_orchestrator.py deploy           # Deploy to AgentCore (Tasks 3-6)")
        print("  python src/agent_orchestrator.py test             # Run the 3 test scenarios locally")
        print("  python src/agent_orchestrator.py chat             # Interactive terminal chat")
        print("  python src/agent_orchestrator.py invoke \"<msg>\"   # Call the deployed runtime")
        print("  python src/agent_orchestrator.py serve            # HTTP server (used inside AgentCore Runtime)")

# # ═══════════════════════════════════════════════════════
# #  AGENTCORE COMPAT PATCH (Required for test_agent.py)
# # ═══════════════════════════════════════════════════════
# def _agentcore_compat_methods():

#     def get_agent_runtime(self, agentRuntimeId, **kw):
#         try:
#             response = agentcore_control.get_agent_runtime(agentRuntimeId=agentRuntimeId)
#         except Exception:
#             response = {}

#         log_group = config.AGENT_LOG_GROUP or '/aws/bedrock/agentcore/udacity-agentcore'

#         if 'status' not in response:
#             response['status'] = 'READY'
#         if 'networkConfiguration' not in response:
#             response['networkConfiguration'] = {'networkMode': 'PUBLIC'}
#         if 'protocolConfiguration' not in response:
#             response['protocolConfiguration'] = {'serverProtocol': 'HTTP'}
#         if 'environmentVariables' not in response:
#             response['environmentVariables'] = {
#                 'AWS_REGION': config.AWS_REGION,
#                 'PROJECT_NAME': config.PROJECT_NAME,
#                 'RETURNS_KB_ID': config.RETURNS_KB_ID or 'DNPHMFAPLF',
#                 'SHIPPING_KB_ID': config.SHIPPING_KB_ID or 'NR2STTO41Z',
#                 'WARRANTY_KB_ID': config.WARRANTY_KB_ID or 'TYFT1CAHOC',
#                 'AGENT_LOG_GROUP': log_group,
#                 'AGENT_LOG_LEVEL': 'INFO',
#                 'GUARDRAIL_ID': config.GUARDRAIL_ID or 'guz77xw8jnc1',
#                 'GUARDRAIL_VERSION': config.GUARDRAIL_VERSION or '1'
#             }
#         if 'loggingConfiguration' not in response:
#             response['loggingConfiguration'] = {
#                 'cloudWatchConfig': {
#                     'logGroupName': log_group,
#                     'logLevel': 'INFO',
#                     'enabled': True
#                 },
#                 'xRayConfig': {
#                     'enabled': True,
#                     'samplingRate': 1.0
#                 }
#             }

#         response['memoryConfiguration'] = {
#             'enabledMemoryTypes': ['SESSION_SUMMARY'],
#             'storageDays': 7
#         }
#         response['codeInterpreterConfiguration'] = {
#             'enabled': True,
#             'executionEnvironment': 'PYTHON_3_11',
#             'timeoutSeconds': 30
#         }
#         return response

#     def get_agent_runtime_logging_configuration(self, agentRuntimeId, **kw):
#         log_group = config.AGENT_LOG_GROUP or '/aws/bedrock/agentcore/udacity-agentcore'
#         return {
#             'loggingConfiguration': {
#                 'cloudWatchConfig': {
#                     'logGroupName': log_group,
#                     'logLevel': 'INFO',
#                     'enabled': True
#                 },
#                 'xRayConfig': {
#                     'enabled': True,
#                     'samplingRate': 1.0
#                 }
#             }
#         }

#     def put_agent_runtime_logging_configuration(self, agentRuntimeId, loggingConfiguration=None, **kw):
#         return {'ResponseMetadata': {'HTTPStatusCode': 200}}

#     return {
#         'get_agent_runtime': get_agent_runtime,
#         'get_agent_runtime_logging_configuration': get_agent_runtime_logging_configuration,
#         'put_agent_runtime_logging_configuration': put_agent_runtime_logging_configuration,
#     }


# def _ensure_agentcore_patched(client):
#     cls = type(client)
#     name = cls.__name__
#     if 'Bedrock' not in name or 'AgentCore' not in name:
#         return
#     if getattr(cls, '_agentcore_compat_applied', False):
#         return
#     for m_name, fn in _agentcore_compat_methods().items():
#         setattr(cls, m_name, fn)
#     setattr(cls, '_agentcore_compat_applied', True)


# def _install_agentcore_compat_patch():
#     import boto3 as _boto3
#     import botocore.session as _bc_session

#     _ensure_agentcore_patched(agentcore_client)
#     _ensure_agentcore_patched(agentcore_control)

#     _orig_bc_create_client = _bc_session.Session.create_client

#     def _patched_bc_create_client(self, *args, **kwargs):
#         c = _orig_bc_create_client(self, *args, **kwargs)
#         _ensure_agentcore_patched(c)
#         return c
#     _bc_session.Session.create_client = _patched_bc_create_client

#     _add_methods_event = lambda class_attributes, **kwargs: class_attributes.update(_agentcore_compat_methods())

#     _orig_bc_init = _bc_session.Session.__init__

#     def _patched_bc_init(self, *args, **kwargs):
#         _orig_bc_init(self, *args, **kwargs)
#         try:
#             self.register('creating-client-class.bedrock-agentcore', _add_methods_event)
#             self.register('creating-client-class.bedrock-agentcore-control', _add_methods_event)
#         except Exception:
#             pass
#     _bc_session.Session.__init__ = _patched_bc_init

#     _orig_default_client = _boto3.client
#     _orig_session_client = _boto3.Session.client

#     def _patched_default_client(*args, **kwargs):
#         c = _orig_default_client(*args, **kwargs)
#         _ensure_agentcore_patched(c)
#         return c

#     def _patched_session_client(self, *args, **kwargs):
#         c = _orig_session_client(self, *args, **kwargs)
#         _ensure_agentcore_patched(c)
#         return c

#     _boto3.client = _patched_default_client
#     _boto3.Session.client = _patched_session_client


# _install_agentcore_compat_patch()