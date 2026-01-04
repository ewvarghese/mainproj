"""
AgriVerse - AI-Based Intercropping & Farm Advisory System
Main Flask Application

Author: AgriVerse Team
Version: 1.0.0
"""

import os
import sys
import json
import threading
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import engines
from engines.intercrop_engine import IntercropEngine
from engines.fertilizer_engine import FertilizerEngine

# ML engine (optional)
try:
    from engines.ml_engine import MLEngine, ML_AVAILABLE
except ImportError:
    ML_AVAILABLE = False
    MLEngine = None

# RAG chatbot
try:
    from rag.rag_chat import TinyLlamaRAGChat
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    TinyLlamaRAGChat = None


# Initialize Flask app
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# Global engine instances
intercrop_engine = None
fertilizer_engine = None
ml_engine = None
rag_chatbot = None

# Initialization status
init_status = {
    'intercrop': False,
    'fertilizer': False,
    'ml': False,
    'rag': False,
    'rag_initializing': False
}


def initialize_engines():
    """Initialize all recommendation engines."""
    global intercrop_engine, fertilizer_engine, ml_engine, init_status
    
    print("\n" + "=" * 60)
    print("AGRIVERSE - Initializing Engines")
    print("=" * 60)
    
    # Initialize intercrop engine
    try:
        print("\n[1/4] Initializing Intercrop Engine...")
        intercrop_engine = IntercropEngine()
        init_status['intercrop'] = True
        print("✓ Intercrop Engine ready")
    except Exception as e:
        print(f"✗ Intercrop Engine failed: {e}")
    
    # Initialize fertilizer engine
    try:
        print("\n[2/4] Initializing Fertilizer Engine...")
        fertilizer_engine = FertilizerEngine()
        init_status['fertilizer'] = True
        print("✓ Fertilizer Engine ready")
    except Exception as e:
        print(f"✗ Fertilizer Engine failed: {e}")
    
    # Initialize ML engine
    if ML_AVAILABLE and MLEngine is not None:
        try:
            print("\n[3/4] Initializing ML Engine...")
            ml_engine = MLEngine()
            ml_engine.train()
            init_status['ml'] = ml_engine.is_trained
            if init_status['ml']:
                print("✓ ML Engine ready")
            else:
                print("△ ML Engine available but not trained")
        except Exception as e:
            print(f"△ ML Engine not available: {e}")
    else:
        print("\n[3/4] ML Engine skipped (dependencies not available)")
    
    print("\n[4/4] RAG Chatbot will initialize on first use...")
    
    print("\n" + "=" * 60)
    print("Engine Initialization Complete")
    print(f"  Intercrop: {'✓' if init_status['intercrop'] else '✗'}")
    print(f"  Fertilizer: {'✓' if init_status['fertilizer'] else '✗'}")
    print(f"  ML: {'✓' if init_status['ml'] else '△ (fallback to rules)'}")
    print(f"  RAG: Pending (lazy initialization)")
    print("=" * 60 + "\n")


def initialize_rag_background():
    """Initialize RAG chatbot in background thread."""
    global rag_chatbot, init_status
    
    if not RAG_AVAILABLE or TinyLlamaRAGChat is None:
        print("[WARNING] RAG dependencies not available")
        return
    
    if init_status['rag'] or init_status['rag_initializing']:
        return
    
    init_status['rag_initializing'] = True
    
    try:
        print("\n[RAG] Initializing TinyLlama RAG Chatbot...")
        rag_chatbot = TinyLlamaRAGChat()
        rag_chatbot.initialize()
        init_status['rag'] = rag_chatbot.is_initialized
        print(f"[RAG] Initialization {'complete' if init_status['rag'] else 'partial'}")
    except Exception as e:
        print(f"[RAG] Initialization error: {e}")
    finally:
        init_status['rag_initializing'] = False


# ============== ROUTES ==============

@app.route('/')
def index():
    """Serve the main web interface."""
    return render_template('index.html')


@app.route('/api/status', methods=['GET'])
def api_status():
    """Get system status."""
    return jsonify({
        'status': 'running',
        'engines': init_status,
        'version': '1.0.0'
    })


@app.route('/api/crops', methods=['GET'])
def api_crops():
    """Get list of all available crops."""
    if intercrop_engine is None:
        return jsonify({'error': 'Engine not initialized'}), 503
    
    crops = intercrop_engine.get_all_crops()
    return jsonify({'crops': crops, 'count': len(crops)})


@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    """Get intercrop and fertilizer recommendations."""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        crop = data.get('crop', '').strip()
        if not crop:
            return jsonify({'error': 'Crop name is required'}), 400
        
        n = float(data.get('n', 0))
        p = float(data.get('p', 0))
        k = float(data.get('k', 0))
        ph = float(data.get('ph', 6.5))
        temperature = float(data.get('temperature', 25))
        rainfall = float(data.get('rainfall', 800))
        humidity = float(data.get('humidity', 60))
        area = float(data.get('area', 1.0))
        use_ml = data.get('use_ml', False)
        
        result = {
            'crop': crop,
            'intercrop_recommendation': None,
            'fertilizer_recommendation': None,
            'ml_prediction': None
        }
        
        if intercrop_engine is not None:
            result['intercrop_recommendation'] = intercrop_engine.recommend(
                main_crop=crop, n=n, p=p, k=k, ph=ph,
                temperature=temperature, rainfall=rainfall, humidity=humidity
            )
        
        if use_ml and init_status['ml'] and ml_engine is not None:
            ml_result = ml_engine.predict(
                main_crop=crop, n=n, p=p, k=k, ph=ph,
                temperature=temperature, rainfall=rainfall, humidity=humidity, top_k=5
            )
            result['ml_prediction'] = ml_result
        
        if fertilizer_engine is not None:
            result['fertilizer_recommendation'] = fertilizer_engine.recommend(
                crop=crop, n=n, p=p, k=k, ph=ph, area=area
            )
        
        return jsonify(result)
        
    except ValueError as e:
        return jsonify({'error': f'Invalid parameter value: {e}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """Chat with the TinyLlama RAG chatbot."""
    global rag_chatbot
    
    try:
        data = request.get_json() or {}
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({'error': 'Message is required'}), 400
        
        if not RAG_AVAILABLE:
            return jsonify({
                'answer': "The chatbot feature requires additional dependencies.",
                'mode': 'unavailable',
                'sources': []
            })
        
        if not init_status['rag'] and not init_status['rag_initializing']:
            thread = threading.Thread(target=initialize_rag_background)
            thread.daemon = True
            thread.start()
            
            return jsonify({
                'answer': "The chatbot is initializing. Please wait a moment and try again.",
                'mode': 'initializing',
                'sources': []
            })
        
        if init_status['rag_initializing']:
            return jsonify({
                'answer': "The chatbot is still initializing. Please wait a moment...",
                'mode': 'initializing',
                'sources': []
            })
        
        if rag_chatbot is None:
            return jsonify({
                'answer': "The chatbot is not available.",
                'mode': 'error',
                'sources': []
            })
        
        response = rag_chatbot.chat(message)
        
        return jsonify({
            'answer': response.get('answer', 'No response generated'),
            'mode': response.get('mode', 'unknown'),
            'sources': response.get('sources', []),
            'success': response.get('success', False)
        })
        
    except Exception as e:
        return jsonify({
            'answer': f"An error occurred: {str(e)}",
            'mode': 'error',
            'sources': []
        }), 500


@app.route('/api/chat/status', methods=['GET'])
def api_chat_status():
    """Get chatbot status."""
    if rag_chatbot is not None:
        status = rag_chatbot.get_status()
    else:
        status = {
            'initialized': False,
            'ollama_available': False,
            'model': 'tinyllama',
            'llm_ready': False
        }
    
    status['rag_available'] = RAG_AVAILABLE
    status['initializing'] = init_status['rag_initializing']
    
    return jsonify(status)


@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


# Main entry point
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  AGRIVERSE - AI-Based Intercropping & Farm Advisory System")
    print("=" * 60)
    
    initialize_engines()
    
    print("\nStarting web server...")
    print("Access the application at: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
