from typing import TypedDict
from langgraph.graph import StateGraph

# 1. Define the Shared State (the workspace passed between steps)
class DentalState(TypedDict):
    image_path: str
    preprocessing_status: str
    confidence_score: float
    agent_decision: str

# 2. Define Step 1: The Preprocessing Node
def mock_preprocessing_node(state: DentalState):
    print("--- [Agent 1] Running OpenCV Preprocessing ---")
    # Simulate cleaning an image
    return {"preprocessing_status": "Completed", "image_path": state["image_path"]}

# 3. Define Step 2: The Vision Model Node (Simulating PyTorch/ResNet)
def mock_vision_model_node(state: DentalState):
    print("--- [Agent 2] Running Vision Model (nnU-Net / ResNet50) ---")
    # Simulate a model outputting a borderline confidence score for early decay
    simulated_score = 0.68 
    return {"confidence_score": simulated_score}

# 4. Define Step 3: The Evaluation & Self-Correction Node
def mock_evaluation_node(state: DentalState):
    print("--- [Agent 3] LangGraph Evaluating Confidence ---")
    score = state["confidence_score"]
    
    if score < 0.75:
        decision = "TRIGGER_ZOOM_ENHANCEMENT_LOOP"
    else:
        decision = "APPROVE_AND_GENERATE_REPORT"
        
    return {"agent_decision": decision}

# 5. Build and Compile the LangGraph Workflow
workflow = StateGraph(DentalState)

# Add our nodes
workflow.add_node("preprocessing", mock_preprocessing_node)
workflow.add_node("vision_model", mock_vision_model_node)
workflow.add_node("evaluation", mock_evaluation_node)

# Connect the nodes in a straight line flow
workflow.set_entry_point("preprocessing")
workflow.add_edge("preprocessing", "vision_model")
workflow.add_edge("vision_model", "evaluation")

# Compile the graph into an executable app
app = workflow.compile()

# 6. Run the Test!
if __name__ == "__main__":
    initial_input = {
        "image_path": "sample_bitewing_xray.png",
        "preprocessing_status": "Pending",
        "confidence_score": 0.0,
        "agent_decision": "Pending"
    }
    
    print("Starting LangGraph Agentic Pipeline Test...\n")
    final_state = app.invoke(initial_input)
    
    print("\n--- Final Pipeline State Output ---")
    print(f"Image File: {final_state['image_path']}")
    print(f"Preprocessing: {final_state['preprocessing_status']}")
    print(f"Model Confidence: {final_state['confidence_score']}")
    print(f"Agent Decision: {final_state['agent_decision']}")