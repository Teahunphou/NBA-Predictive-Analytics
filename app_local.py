"""Local historical NBA player points dashboard. Run with streamlit run app_local.py."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.features import FEATURE_COLUMNS, MIN_HISTORY
from src.predict import load_model, predict_player_points

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'phase8'


def read_history(root=ROOT):
    """Join eligible test observations to player names, without refitting."""
    games = pd.read_csv(root / 'data/processed/nba_test.csv',
                        dtype={'personId': 'Int64', 'gameId': 'string'},
                        parse_dates=['gameDate'])
    names = pd.read_csv(root / 'data/raw/nba_test_2025_2026.csv',
                        usecols=['personId', 'firstName', 'lastName'],
                        dtype={'personId': 'Int64'})
    names = names.drop_duplicates('personId').copy()
    names['Player'] = (names['firstName'].fillna('') + ' ' +
                       names['lastName'].fillna('')).str.strip()
    games = games.merge(names[['personId', 'Player']], on='personId',
                        how='left', validate='many_to_one')
    games['Player'] = games['Player'].fillna('Unknown player').replace('', 'Unknown player')
    games['Player label'] = games['Player'] + ' (ID ' + games['personId'].astype(str) + ')'
    games['Game label'] = (games['gameDate'].dt.strftime('%Y-%m-%d') + ' | ' +
                           games['playerteamName'] + ' vs ' + games['opponentteamName'] +
                           ' | ' + games['home'].map({1: 'Home', 0: 'Away'}).fillna('Location unknown') +
                           ' | ' + games['gameId'])
    return games.sort_values(['Player', 'gameDate', 'gameId']).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def cached_history():
    return read_history()


@st.cache_resource(show_spinner=False)
def cached_model():
    return load_model()


def score_game(row, system):
    predicted = float(predict_player_points(row, system=system)[0])
    actual = float(row['points'])
    return predicted, actual, abs(predicted - actual)


def overview():
    st.header('Research overview')
    st.write('Estimate individual NBA player points using historical performance and pre-game information. The frozen Tuned XGBoost pipeline uses 15 predictors and requires at least 10 prior eligible appearances.')
    a, b, c = st.columns(3)
    a.metric('Training observations', '70,224')
    b.metric('Validation observations', '25,225')
    c.metric('Test observations', '25,650')
    st.subheader('Chronological evaluation')
    st.dataframe(pd.DataFrame({'Partition': ['Training', 'Validation', 'Testing'],
                               'Seasons': ['2021–22 to 2023–24', '2024–25', '2025–26'],
                               'Observations': [70224, 25225, 25650]}), hide_index=True)
    st.write('Four regression algorithms were compared: Linear Regression, Decision Tree, Random Forest and XGBoost.')
    st.caption('Local verification: 19 automated tests passed in the original research environment. This is not a claim of live prediction accuracy.')


def player_prediction():
    st.header('Historical player prediction')
    st.caption('Choose a recorded 2025–26 game. These are retrospective predictions, not forecasts for upcoming games.')
    try:
        games = cached_history()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f'Historical data could not be loaded: {exc}')
        st.info('Keep data/processed/nba_test.csv and data/raw/nba_test_2025_2026.csv in your local project. Do not upload the full datasets to GitHub.')
        return
    if games.empty:
        st.warning('No eligible games found.')
        return
    players = sorted(games['Player label'].unique())
    default = next((i for i, p in enumerate(players) if p.startswith('Kevin Durant (')), 0)
    player = st.selectbox('Player', players, index=default)
    choices = games.loc[games['Player label'].eq(player)]
    labels = choices['Game label'].tolist()
    default_game = next((i for i, label in enumerate(labels) if label.startswith('2025-10-21') and player.startswith('Kevin Durant (')), 0)
    game = st.selectbox('Historical game', labels, index=default_game, key='game_' + player)
    selected = choices.loc[choices['Game label'].eq(game)]
    if len(selected) != 1:
        st.error('Game selection is not unique.')
        return
    row = selected.iloc[0].to_dict()
    if st.button('Generate prediction', type='primary'):
        try:
            with st.spinner('Loading model and generating prediction…'):
                predicted, actual, error = score_game(row, cached_model())
            st.session_state['historical_prediction'] = (player, game, predicted, actual, error)
        except Exception as exc:
            st.session_state.pop('historical_prediction', None)
            st.error(f'Prediction failed: {exc}')
            st.info('Run Streamlit with the original Python interpreter and matching scikit-learn/XGBoost versions.')
    result = st.session_state.get('historical_prediction')
    if result and result[:2] == (player, game):
        predicted, actual, error = result[2:]
        a, b, c = st.columns(3)
        a.metric('Predicted points', f'{predicted:.2f}')
        b.metric('Actual points', f'{actual:.0f}')
        c.metric('Absolute error', f'{error:.2f}')
        chart_data = pd.DataFrame({'Result': ['Predicted', 'Actual'],
                                   'Points': [predicted, actual]})
        upper = max(5.0, max(predicted, actual) * 1.18)
        base = alt.Chart(chart_data).encode(
            x=alt.X('Result:N', sort=['Predicted', 'Actual'], title=None,
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y('Points:Q', title='Points',
                    scale=alt.Scale(domain=[0, upper], zero=True)),
            tooltip=['Result:N', alt.Tooltip('Points:Q', format='.2f')])
        bars = base.mark_bar(size=70).encode(
            color=alt.Color('Result:N', scale=alt.Scale(
                domain=['Predicted', 'Actual'], range=['#2563eb', '#0d9488']), legend=None))
        labels = base.mark_text(dy=-10, fontSize=14).encode(text=alt.Text('Points:Q', format='.2f'))
        st.altair_chart((bars + labels).properties(height=280), width='stretch')
        st.caption('Actual points are used only for retrospective comparison, not as a model input.')
    with st.expander('Inspect the 15 pre-game predictors'):
        st.dataframe(pd.DataFrame({'Predictor': list(FEATURE_COLUMNS),
                                   'Value': [str(row[c]) for c in FEATURE_COLUMNS]}), hide_index=True)


def performance():
    st.header('Model performance')
    st.caption('Recorded research results, not a new evaluation performed by this dashboard.')
    try:
        test = pd.read_csv(RESULTS / 'final_test_results.csv').iloc[0]
        a, b, c = st.columns(3)
        a.metric('Test MAE', f'{test["MAE"]:.4f}')
        b.metric('Test RMSE', f'{test["RMSE"]:.4f}')
        c.metric('Test R²', f'{test["R2"]:.4f}')
        comparison = pd.read_csv(RESULTS / 'model_comparison.csv').sort_values('MAE')
        st.subheader('Validation MAE by model (lower is better)')
        base = alt.Chart(comparison).encode(
            y=alt.Y('Model:N', sort=alt.SortField(field='MAE', order='ascending'), title=None),
            x=alt.X('MAE:Q', title='Mean absolute error (points)',
                    scale=alt.Scale(domain=[0, max(1.0, float(comparison['MAE'].max()) * 1.18)], zero=True)),
            tooltip=['Model:N', alt.Tooltip('MAE:Q', format='.4f')])
        bars = base.mark_bar(size=26).encode(color=alt.condition(
            alt.datum.Model == 'Tuned XGBoost', alt.value('#2563eb'), alt.value('#94a3b8')))
        labels = base.mark_text(align='left', dx=6).encode(text=alt.Text('MAE:Q', format='.4f'))
        st.altair_chart((bars + labels).properties(height=220), width='stretch')
        st.dataframe(comparison.round(4), hide_index=True)
        ci = pd.read_csv(RESULTS / 'confidence_intervals.csv').iloc[0]
        st.write(f'Recorded 95% bootstrap interval for test MAE: {ci["Lower 95%"]:.4f}–{ci["Upper 95%"]:.4f} points.')
        st.caption('This interval describes uncertainty in aggregate MAE, not an individual game prediction interval.')
    except (OSError, KeyError, ValueError, IndexError) as exc:
        st.warning(f'Research summary files unavailable: {exc}')
    st.info('The final model selection was revised after the original test evaluation. The reported XGBoost results are a post-hoc historical comparison, not a fresh independent holdout evaluation.')


def methodology():
    st.header('Methodology and limitations')
    st.write('Historical statistics are shifted by one appearance before rolling calculations. The fitted preprocessing pipeline and XGBoost model are reused without retraining.')
    st.write(f'Eligible players need at least {MIN_HISTORY} previous appearances. Predictions assume participation; injuries, lineup changes and expected minutes are not explicitly modeled.')
    st.markdown('Dataset: [Historical NBA Data and Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores), research version 561.')
    st.write('The local dashboard reads the existing prepared research files. It does not download live data, predict future scheduled games, or redistribute the source datasets.')
    st.write('Educational and research use only. Predictions are uncertain statistical estimates, not guaranteed outcomes.')
    card = ROOT / 'models/model_card.md'
    if card.is_file():
        with st.expander('Full model card'):
            st.markdown(card.read_text(encoding='utf-8'))


def main():
    st.set_page_config(page_title='NBA Predictive Analytics', page_icon='🏀', layout='wide')
    st.title('NBA Predictive Analytics')
    st.caption('Player points regression | Tuned XGBoost | Historical research dashboard')
    page = st.sidebar.radio('Navigation', ['Overview', 'Player Prediction', 'Model Performance', 'Methodology'], index=1)
    st.sidebar.caption('Historical mode · 2025–26 test season')
    if page == 'Overview':
        overview()
    elif page == 'Player Prediction':
        player_prediction()
    elif page == 'Model Performance':
        performance()
    else:
        methodology()


if __name__ == '__main__':
    main()

