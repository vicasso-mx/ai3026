import os
import json
from dotenv import load_dotenv

# Add references
# Agrega las referencias
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.projects.models import PromptAgentDefinition, FunctionTool
from openai.types.responses.response_input_param import (
    FunctionCallOutput,
    ResponseInputParam,
)
from functions import (
    next_visible_event,
    calculate_observation_cost,
    generate_observation_report,
)


def main():
    # Clear the console
    os.system("cls" if os.name == "nt" else "clear")

    # Load environment variables from .env file
    load_dotenv()
    project_endpoint = os.getenv("PROJECT_ENDPOINT")
    model_deployment = os.getenv("MODEL_DEPLOYMENT_NAME")

    # Connect to the project client
    # Conéctate al cliente del proyecto
    with (
        DefaultAzureCredential() as credential,
        AIProjectClient(
            endpoint=project_endpoint, credential=credential
        ) as project_client,
        project_client.get_openai_client() as openai_client,
    ):

        # Define the event function tool
        # Define la herramienta de consulta de eventos
        event_tool = FunctionTool(
            name="next_visible_event",
            description="Get the next visible event in a given location.",
            parameters={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "continent to find the next visible event in (e.g. 'north_america', 'south_america', 'australia')",
                    },
                },
                "required": ["location"],
                "additionalProperties": False,
            },
            strict=True,
        )

        # Define the observation cost function tool
        # Define la herramienta para calcular el costo de la observación
        cost_tool = FunctionTool(
            name="calculate_observation_cost",
            description="Calculate the cost of an observation based on the telescope tier, number of hours, and priority level.",
            parameters={
                "type": "object",
                "properties": {
                    "telescope_tier": {
                        "type": "string",
                        "description": "the tier of the telescope (e.g. 'standard', 'advanced', 'premium')",
                    },
                    "hours": {
                        "type": "number",
                        "description": "the number of hours for the observation",
                    },
                    "priority": {
                        "type": "string",
                        "description": "the priority level of the observation (e.g. 'low', 'normal', 'high')",
                    },
                },
                "required": ["telescope_tier", "hours", "priority"],
                "additionalProperties": False,
            },
            strict=True,
        )

        # Define the observation report generation function tool
        # Define la herramienta para generar el informe de observación
        report_tool = FunctionTool(
            name="generate_observation_report",
            description="Generate a report summarizing an astronomical observation",
            parameters={
                "type": "object",
                "properties": {
                    "event_name": {
                        "type": "string",
                        "description": "the name of the astronomical event being observed",
                    },
                    "location": {
                        "type": "string",
                        "description": "the location of the observer",
                    },
                    "telescope_tier": {
                        "type": "string",
                        "description": "the tier of the telescope used for the observation (e.g. 'standard', 'advanced', 'premium')",
                    },
                    "hours": {
                        "type": "number",
                        "description": "the number of hours the telescope was used for the observation",
                    },
                    "priority": {
                        "type": "string",
                        "description": "the priority level of the observation (e.g. 'low', 'normal', 'high')",
                    },
                    "observer_name": {
                        "type": "string",
                        "description": "the name of the person who conducted the observation",
                    },
                },
                "required": [
                    "event_name",
                    "location",
                    "telescope_tier",
                    "hours",
                    "priority",
                    "observer_name",
                ],
                "additionalProperties": False,
            },
            strict=True,
        )

        # Create a new agent with the function tools
        # Crea un agente con las herramientas basadas en funciones
        agent = project_client.agents.create_version(
            agent_name="astronomy-agent",
            definition=PromptAgentDefinition(
                model=model_deployment,
                instructions="""You are an astronomy observations assistant that helps users find 
                information about astronomical events and calculate telescope rental costs. 
                Use the available tools to assist users with their inquiries.""",
                tools=[event_tool, cost_tool, report_tool],
            ),
        )

        # Create a thread for the chat session
        # Crea un hilo para la sesión de chat
        conversation = openai_client.conversations.create()

        functions = {
            "next_visible_event": next_visible_event,
            "calculate_observation_cost": calculate_observation_cost,
            "generate_observation_report": generate_observation_report,
        }
        agent_ref = {
            "agent_reference": {"name": agent.name, "type": "agent_reference"}
        }

        while True:
            user_input = input(
                "Enter a prompt for the astronomy agent. Use 'quit' to exit.\nUSER: "
            ).strip()
            if user_input.lower() == "quit":
                break
            if not user_input:
                continue

            # Envía el mensaje una sola vez en la conversación actual.
            input_list: ResponseInputParam = [
                {"role": "user", "content": user_input}
            ]

            # Completa todas las rondas de herramientas antes de pedir otro mensaje.
            while True:
                response = openai_client.responses.create(
                    conversation=conversation.id,
                    extra_body=agent_ref,
                    input=input_list,
                )
                if response.status in ("failed", "cancelled", "incomplete"):
                    print(f"Response {response.status}: {response.error or response.incomplete_details}")
                    # Evita reutilizar una conversación con llamadas sin resolver.
                    conversation = openai_client.conversations.create()
                    print("Started a new conversation.")
                    break

                input_list = []
                for item in response.output:
                    if item.type != "function_call":
                        continue

                    print(f"FUNCTION: {item.name}")
                    try:
                        if item.name not in functions:
                            raise ValueError(f"Unknown function: {item.name}")
                        arguments = json.loads(item.arguments)
                        result = functions[item.name](**arguments)
                        if not isinstance(result, str):
                            result = json.dumps(result, ensure_ascii=False, default=str)
                    except Exception as error:
                        print(f"Function error: {error}")
                        result = json.dumps({"error": f"{item.name} failed"})

                    # Cada llamada debe recibir su propio resultado con el mismo ID.
                    input_list.append(
                        FunctionCallOutput(
                            type="function_call_output",
                            call_id=item.call_id,
                            output=result,
                        )
                    )

                if not input_list:
                    print(f"AGENT: {response.output_text or '[No text returned]'}")
                    break

        # Elimina la versión al salir del chat, con el cliente todavía abierto.
        project_client.agents.delete_version(
            agent_name=agent.name, agent_version=agent.version
        )
        print("Deleted agent.")


if __name__ == "__main__":
    main()

