# Predictive Machine Maintenance Using Markov Process

## Project Overview

**Predictive Machine Maintenance Using Markov Process** is an interactive Streamlit dashboard that simulates machine health conditions over time using a Markov chain.

The project models how a machine can move between different health states, from fully operational to failure. A transition probability matrix is used to generate a possible sequence of machine conditions. The dashboard displays the simulation results, machine degradation trend, and transition probabilities.

The main objective is to understand how Markov processes can support predictive maintenance planning and help reduce unexpected machine downtime.

## Objectives

- Model machine health using a Markov process.
- Define transition probabilities between machine health states.
- Simulate machine condition over a selected number of time steps.
- Track the machine's state at each simulation step.
- Visualize the machine degradation trend.
- Identify whether a failure state occurs during the simulation.

## Machine Health States

The project uses four machine health states:

| State ID | State | Description |
|---|---|---|
| S1 | Operational | Machine is fully operational. |
| S2 | Minor Wear | Machine shows minor signs of wear. |
| S3 | Major Fault | Machine has a major fault. |
| S4 | Failure | Machine has failed. |

## Markov Transition Probability Matrix

The application uses the following transition probability matrix:

| Current State | S1: Operational | S2: Minor Wear | S3: Major Fault | S4: Failure |
|---|---:|---:|---:|---:|
| S1: Operational | 0.7 | 0.2 | 0.1 | 0.0 |
| S2: Minor Wear | 0.2 | 0.5 | 0.2 | 0.1 |
| S3: Major Fault | 0.0 | 0.3 | 0.4 | 0.3 |
| S4: Failure | 0.0 | 0.0 | 0.0 | 1.0 |

Each row represents the probabilities of moving from the current state to the next state. The probabilities in each row add up to 1.

The Failure state is absorbing in this model: once the machine reaches Failure, it remains in that state.

## Dashboard Features

- **Initial Machine State:** Select the starting condition from Operational, Minor Wear, Major Fault, or Failure.
- **Simulation Time Steps:** Select the simulation length from 5 to 50 steps.
- **Summary Metrics:** View the initial state, final state, total steps, and whether failure was triggered.
- **State Transition Log:** View the machine condition recorded at each step.
- **Machine Degradation Trend:** View a plot of the machine's health state over time.
- **Health State Reference:** View the four machine states and their descriptions.
- **Transition Probability Matrix:** View the probabilities used by the simulation.
- **Conclusion:** Review how transition probabilities can help explain machine degradation and maintenance planning.

## Technologies Used

- **Python** – Core programming language
- **Streamlit** – Interactive web dashboard
- **NumPy** – Probability-based state simulation
- **Pandas** – Tabular data handling and display
- **Matplotlib** – Machine degradation visualization
- **Jupyter Notebook** – Interactive development and experimentation

## Project Structure

```text
Predictive-Machine-Maintenance/
│
├── app.py
├── Predictive Machine Maintenance using Markov Process.ipynb
├── README.md
└── requirements.txt
```

Keep the Jupyter Notebook in the project folder if you want to include the notebook work alongside the Streamlit application.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Predictive-Machine-Maintenance
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

If you do not have a `requirements.txt` file yet, install the packages directly:

```bash
pip install streamlit numpy pandas matplotlib
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard will open in your default browser. If it does not open automatically, use the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## How to Use the Dashboard

1. Start the application using the command above.
2. In the sidebar, choose the initial machine health state.
3. Set the required number of simulation time steps.
4. Review the summary metrics displayed at the top.
5. Open **Simulation & Visualization** to inspect the state transition log and degradation graph.
6. Open **Matrix, Setup & Conclusion** to review the health states and transition probability matrix.

## How the Simulation Works

1. The selected initial state is converted into a state index.
2. The application reads the corresponding row of the transition probability matrix.
3. NumPy's random choice function selects the next state according to those probabilities.
4. The process repeats for the selected number of time steps.
5. The application displays the recorded states and plots their progression.

## Important Note

This project performs a **probability-based simulation** using a predefined transition matrix. It does not currently connect to physical machines, collect live sensor readings, or train a machine-learning model on historical maintenance data. The simulated sequence can vary between runs because state transitions are randomly sampled.

The transition probabilities are assumptions defined in the application and should be calibrated using real machine data before using this approach for operational maintenance decisions.

## Conclusion

The project demonstrates how a Markov process can represent machine health transitions and simulate possible degradation patterns. By examining the transition probability matrix and simulated machine states, users can understand how probabilistic modeling may support predictive maintenance planning and help reduce unexpected downtime.

## Author

**Aniket Andhale**

---

If you find this project useful, feel free to ⭐ the repository.
