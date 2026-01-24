# src/utils/logging_utils.py

from datetime import datetime

def log(log_file, message):
    """Write message to log file with timestamp"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_message = f"[{timestamp}] {message}\n"
    
    with open(log_file, 'a') as f:
        f.write(log_message)
    
    # print(message)
