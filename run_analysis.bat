@echo off
cd /d "%~dp0"
pip install -r requirements.txt
python run_analysis.py --episodes 80 --max-steps 20 --data-path "c:\Users\lwong\Desktop\Metaverse Recommendation Model\DQNAgent_Model\data\simulated_50_customers_full_data_v2.csv"
pause
