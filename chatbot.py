#!/usr/bin/env python3
"""
Gemini API Terminal Chatbot
A simple terminal-based chatbot using Google's Gemini AI model with real-time awareness
"""

import os
import sys
import json
from typing import List, Dict, Any
import requests
import argparse
from datetime import datetime

class GeminiChatbot:
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash", enable_realtime: bool = True):
        """
        Initialize the Gemini chatbot
        
        Args:
            api_key (str): Your Google AI API key
            model (str): The Gemini model to use
            enable_realtime (bool): Enable real-time information requests
        """
        self.api_key = api_key
        self.model = model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.conversation_history: List[Dict[str, str]] = []
        self.enable_realtime = enable_realtime
        
        # System prompt for real-time awareness
        self.system_prompt = """You are a helpful AI assistant with access to current information. 
When users ask about current events, recent news, today's weather, stock prices, or any time-sensitive information, 
please provide the most accurate and up-to-date information you can. If you're unsure about very recent information, 
acknowledge the limitations and suggest where users might find the most current data.

Today's date is: """ + datetime.now().strftime("%B %d, %Y")
        
        # Keywords that might indicate need for real-time information
        self.realtime_keywords = [
            'current', 'today', 'now', 'latest', 'recent', 'breaking', 'news',
            'weather', 'stock', 'price', 'what\'s happening', 'update',
            'this week', 'this month', 'this year', '2024', '2025',
            'trending', 'live', 'real-time', 'currently'
        ]

    def _needs_realtime_info(self, query: str) -> bool:
        """
        Check if the query might need real-time information
        
        Args:
            query (str): User query
            
        Returns:
            bool: True if real-time info might be needed
        """
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in self.realtime_keywords)
    
    def _enhance_query_for_realtime(self, user_input: str) -> str:
        """
        Enhance user query with real-time context for better Gemini responses
        
        Args:
            user_input (str): Original user input
            
        Returns:
            str: Enhanced query with real-time context
        """
        current_date = datetime.now().strftime("%B %d, %Y")
        current_time = datetime.now().strftime("%I:%M %p")
        
        enhanced_query = f"""Current date and time: {current_date} at {current_time}
        
User question: {user_input}

Please provide the most current and accurate information available for this query. If this is asking about recent events, current conditions, or time-sensitive information, please do your best to provide up-to-date details. If you don't have access to real-time data for specific current events, please acknowledge this and suggest reliable sources where the user can find the most current information."""
        
        return enhanced_query

    def _make_request(self, messages: List[Dict[str, Any]]) -> str:
        """
        Make a request to the Gemini API
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            str: The AI's response
        """
        url = f"{self.base_url}/{self.model}:generateContent"
        
        # Convert messages to Gemini format
        contents = []
        
        # Add system prompt as first message if conversation is starting
        if len(messages) == 1:
            contents.append({
                "parts": [{"text": self.system_prompt}],
                "role": "user"
            })
            contents.append({
                "parts": [{"text": "I understand. I'll provide current information when possible and be transparent about my knowledge limitations for very recent events."}],
                "role": "model"
            })
        
        for msg in messages:
            contents.append({
                "parts": [{"text": msg["content"]}],
                "role": "user" if msg["role"] == "user" else "model"
            })
        
        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0.7,
                "topK": 40,
                "topP": 0.95,
                "maxOutputTokens": 1024,
            }
        }
        
        headers = {
            "Content-Type": "application/json",
        }
        
        params = {
            "key": self.api_key
        }
        
        try:
            response = requests.post(url, json=payload, headers=headers, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if "candidates" in data and len(data["candidates"]) > 0:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            else:
                return "Sorry, I couldn't generate a response. Please try again."
                
        except requests.exceptions.RequestException as e:
            return f"Error making request: {str(e)}"
        except KeyError as e:
            return f"Error parsing response: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"
    
    def chat(self, user_input: str) -> str:
        """
        Send a message to the chatbot and get a response
        
        Args:
            user_input (str): The user's message
            
        Returns:
            str: The chatbot's response
        """
        # Check if we need real-time information and enhance the query
        if self.enable_realtime and self._needs_realtime_info(user_input):
            print("🌐 Processing real-time query...")
            enhanced_input = self._enhance_query_for_realtime(user_input)
            self.conversation_history.append({"role": "user", "content": enhanced_input})
        else:
            # Add user message to history normally
            self.conversation_history.append({"role": "user", "content": user_input})
        
        # Get response from Gemini
        response = self._make_request(self.conversation_history)
        
        # Add assistant response to history (with original user input for better context)
        if self.enable_realtime and self._needs_realtime_info(user_input):
            # Replace the enhanced query with original for better conversation flow
            self.conversation_history[-1] = {"role": "user", "content": user_input}
        
        self.conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    def toggle_realtime(self):
        """Toggle real-time information capability"""
        self.enable_realtime = not self.enable_realtime
        status = "enabled" if self.enable_realtime else "disabled"
        print(f"🌐 Real-time information {status}")
        
    def clear_history(self):
        """Clear the conversation history"""
        self.conversation_history = []
        
    def save_conversation(self, filename: str):
        """Save conversation to a JSON file"""
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump({
                    "timestamp": datetime.now().isoformat(),
                    "model": self.model,
                    "conversation": self.conversation_history
                }, f, indent=2, ensure_ascii=False)
            print(f"Conversation saved to {filename}")
        except Exception as e:
            print(f"Error saving conversation: {e}")
    
    def load_conversation(self, filename: str):
        """Load conversation from a JSON file"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.conversation_history = data.get("conversation", [])
            print(f"Conversation loaded from {filename}")
        except Exception as e:
            print(f"Error loading conversation: {e}")


def print_help():
    """Print available commands"""
    help_text = """
Available commands:
    /help       - Show this help message
    /clear      - Clear conversation history
    /save       - Save conversation to file
    /load       - Load conversation from file
    /history    - Show conversation history
    /realtime   - Toggle real-time information mode on/off
    /quit       - Exit the chatbot
    /exit       - Exit the chatbot
    
    Real-time features (Gemini API only):
    • Enhanced responses for current events and time-sensitive queries
    • Automatic date/time context for better accuracy
    • Optimized prompting for up-to-date information
    
    Examples:
    "What's the current weather like?"
    "Latest developments in AI technology"
    "What's happening in the news today?"
    "Current stock market trends"
    
    Note: Responses depend on Gemini's training data and built-in capabilities.
    
    Just type your question to chat with Gemini!
    """
    print(help_text)


def main():
    parser = argparse.ArgumentParser(description="Gemini API Terminal Chatbot")
    parser.add_argument("--api-key", help="Google AI API key")
    parser.add_argument("--model", default="gemini-1.5-flash", help="Gemini model to use")
    parser.add_argument("--load", help="Load conversation from file")
    parser.add_argument("--no-realtime", action="store_true", help="Disable real-time information mode")
    
    args = parser.parse_args()
    
    # Get API key from argument or environment variable
    api_key = args.api_key or os.getenv("GEMINI_API_KEY")
    
    # If no API key found, prompt user to enter it
    if not api_key:
        print("No API key found in arguments or environment variables.")
        print("\nTo get an API key, visit: https://makersuite.google.com/app/apikey")
        print("Create a free API key and paste it below:")
        api_key = input("\nEnter your Gemini API key: ").strip()
        
        if not api_key:
            print("❌ No API key provided. Exiting...")
            sys.exit(1)
            
        # Optionally save the API key to environment for future use
        save_key = input("\nSave this API key as environment variable for future use? (y/n): ").strip().lower()
        if save_key in ['y', 'yes']:
            print("\nTo save permanently, add this line to your shell profile:")
            print(f'export GEMINI_API_KEY="{api_key}"')
            print("Or on Windows: set GEMINI_API_KEY={api_key}")
            os.environ["GEMINI_API_KEY"] = api_key
    
    # Initialize chatbot
    chatbot = GeminiChatbot(api_key, args.model, enable_realtime=not args.no_realtime)
    
    # Load conversation if specified
    if args.load:
        chatbot.load_conversation(args.load)
    
    print("=" * 60)
    print("🤖 Gemini AI Terminal Chatbot with Real-time Awareness")
    print("=" * 60)
    print(f"Model: {args.model}")
    realtime_status = "enabled" if not args.no_realtime else "disabled"
    print(f"Real-time mode: {realtime_status}")
    print("Type '/help' for available commands or just start chatting!")
    print("Type '/quit' or '/exit' to exit")
    print("-" * 60)
    
    try:
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['/quit', '/exit']:
                    print("\n👋 Goodbye! Thanks for chatting!")
                    break
                elif user_input.lower() == '/help':
                    print_help()
                    continue
                elif user_input.lower() == '/clear':
                    chatbot.clear_history()
                    print("✅ Conversation history cleared!")
                    continue
                elif user_input.lower() == '/history':
                    if chatbot.conversation_history:
                        print("\n📚 Conversation History:")
                        for i, msg in enumerate(chatbot.conversation_history):
                            role = "👤 You" if msg["role"] == "user" else "🤖 Gemini"
                            print(f"{i+1}. {role}: {msg['content'][:100]}...")
                    else:
                        print("No conversation history yet.")
                    continue
                elif user_input.lower() == '/realtime':
                    chatbot.toggle_realtime()
                    continue
                elif user_input.lower() == '/save':
                    filename = input("Enter filename (default: conversation.json): ").strip()
                    if not filename:
                        filename = "conversation.json"
                    chatbot.save_conversation(filename)
                    continue
                elif user_input.lower() == '/load':
                    filename = input("Enter filename: ").strip()
                    if filename:
                        chatbot.load_conversation(filename)
                    continue
                
                # Get response from chatbot
                print("\n🤖 Gemini: ", end="")
                response = chatbot.chat(user_input)
                print(response)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Thanks for chatting!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye! Thanks for chatting!")


if __name__ == "__main__":
    main()