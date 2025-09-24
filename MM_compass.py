import json
import logging
import re
import time
import os
from typing import Optional, List, Tuple, Dict, Any, Callable
from scipy.stats import norm as scipy_norm
from scipy.optimize import minimize
import datetime as dt
import numpy as np
import pandas as pd
import requests
import ccxt
import altair as alt
from datetime import datetime, timedelta, timezone
import streamlit as st
import copy
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==============================================================================
# CONFIGURATION AND SETUP
# ==============================================================================
st.set_page_config(layout="wide", page_title="Crypto Options Dashboard", page_icon="📈")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s", handlers=[logging.StreamHandler()])
RISK_FREE_RATE_GLOBAL = 0.05
for lib in ["requests", "urllib3", "matplotlib"]: logging.getLogger(lib).setLevel(logging.WARNING)
# API_DELAY_TICKER removed - using parallel processing instead
CC_FINDER_TOP_N_OPTIONS = 10
MAX_WORKERS = 8  # Number of parallel workers for ticker fetching (optimized for Deribit rate limits)

# ==============================================================================
# API ROBUSTNESS & DATA FETCHING
# ==============================================================================
def with_retries(max_retries: int = 3, initial_delay: float = 1.0, backoff_factor: float = 2.0):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Optional[Any]:
            delay = initial_delay
            for i in range(max_retries):
                try: return func(*args, **kwargs)
                except (requests.exceptions.RequestException, ccxt.NetworkError) as e:
                    logging.warning(f"API call to {func.__name__} failed (Attempt {i+1}/{max_retries}): {e}. Retrying in {delay:.1f}s..."); time.sleep(delay); delay *= backoff_factor
            logging.error(f"API call to {func.__name__} failed after {max_retries} retries."); return None
        return wrapper
    return decorator

@st.cache_data(ttl=600)
@with_retries()
def fetch_instruments(coin: str = None) -> List[Dict[str, Any]]:
    try:
        exchange = get_deribit_exchange()
        markets = exchange.fetch_markets()
        # Filter for options only and convert to the expected format
        option_instruments = []
        for market in markets:
            if market.get('type') == 'option':
                # If coin is specified, filter by coin
                if coin and market.get('base') != coin.upper():
                    continue
                    
                # Convert Deribit market format to expected format
                instrument = {
                    'instrument_name': market['id'],
                    'type': market.get('type', 'option'),
                    'base': market.get('base'),
                    'quote': market.get('quote'),
                    'strike': market.get('strike'),
                    'expiry': market.get('expiry'),
                    'option_type': market.get('optionType'),  # Deribit uses 'optionType' not 'option_type'
                    'active': market.get('active', True)
                }
                option_instruments.append(instrument)
        return option_instruments
    except Exception as e:
        logging.error(f"Failed to fetch instruments from Deribit: {e}")
        return []

# Create a global exchange instance to reuse connections
_deribit_exchange = None

def get_deribit_exchange():
    global _deribit_exchange
    if _deribit_exchange is None:
        _deribit_exchange = ccxt.deribit()
    return _deribit_exchange

@st.cache_data(ttl=30)
@with_retries()
def fetch_ticker(instr_name: str) -> Optional[dict]:
    try:
        exchange = get_deribit_exchange()
        ticker = exchange.fetch_ticker(instr_name)
        # Convert CCXT ticker format to expected format
        info = ticker.get('info', {})
        result = {
            'mark_price': info.get('mark_price') or ticker.get('last') or ticker.get('bid') or ticker.get('ask'),
            'iv': info.get('mark_iv'),  # Deribit provides implied volatility in info
            'open_interest': info.get('open_interest'),
            'volume': ticker.get('baseVolume'),
            'bid': info.get('best_bid_price') or ticker.get('bid'),
            'ask': info.get('best_ask_price') or ticker.get('ask'),
            'last': info.get('last_price') or ticker.get('last'),
            'timestamp': ticker.get('timestamp')
        }
        return result
    except Exception as e:
        logging.error(f"Failed to fetch ticker for {instr_name} from Deribit: {e}")
        return None

@st.cache_data(ttl=600)
def fetch_historical_data(symbol_pair: str, exchange_id: str = 'kraken', days_lookback: int = 365, timeframe='1d') -> pd.DataFrame:
    try:
        exchange_class = getattr(ccxt, exchange_id); exchange = exchange_class()
        if not exchange.has['fetchOHLCV']: return pd.DataFrame()
        
        # Convert symbol format for Deribit
        if exchange_id == 'deribit' and '/' in symbol_pair:
            # Convert BTC/USD to BTC-PERPETUAL for Deribit
            base = symbol_pair.split('/')[0]
            symbol_pair = f"{base}-PERPETUAL"
        
        since = exchange.parse8601((datetime.now(timezone.utc) - timedelta(days=days_lookback)).isoformat())
        limit = days_lookback + 5 if timeframe == '1d' else (days_lookback * 24) + 5
        ohlcv = exchange.fetch_ohlcv(symbol_pair, timeframe=timeframe, since=since, limit=limit)
        if not ohlcv: return pd.DataFrame()
        
        # Use standard OHLCV column names and rename close to mark_price_close for consistency
        df = pd.DataFrame(ohlcv, columns=['date_time', 'open', 'high', 'low', 'close', 'volume'])
        df = df.rename(columns={'close': 'mark_price_close'})
        df['date_time'] = pd.to_datetime(df['date_time'], unit='ms', utc=True)
        return df
    except Exception as e: logging.error(f"CCXT fetch failed for {symbol_pair} on {exchange_id}: {e}"); return pd.DataFrame()

def check_api_health() -> bool:
    try:
        exchange = get_deribit_exchange()
        # Test by trying to fetch markets
        markets = exchange.fetch_markets()
        return len(markets) > 0
    except Exception as e: 
        logging.error(f"Deribit API Health Check Failed: {e}")
        return False

def fetch_ticker_for_instrument(instrument: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Fetch ticker data for a single instrument. Returns (index, enriched_instrument)."""
    import time
    time.sleep(0.1)  # Small delay to respect rate limits
    try:
        ticker_data = fetch_ticker(instrument['instrument_name'])
        if ticker_data:
            instrument.update(ticker_data)
        return instrument.get('_index', 0), instrument
    except Exception as e:
        logging.warning(f"Failed to fetch ticker for {instrument.get('instrument_name', 'unknown')}: {e}")
        return instrument.get('_index', 0), instrument

def filter_instruments_by_sigma_range(instruments: List[Dict[str, Any]], coin: str, current_price: float, sigma_multiplier: float = 2.0) -> List[Dict[str, Any]]:
    """
    Filter instruments to only include those within sigma_multiplier standard deviations from current price.
    This focuses on the most relevant options near the money.
    """
    if current_price is None or current_price <= 0:
        return instruments
    
    # Calculate price range based on sigma
    # For options, we typically use a reasonable volatility assumption (e.g., 50-100% annualized)
    # We'll use a conservative 80% volatility for the calculation
    annual_volatility = 0.8
    time_to_expiry = 30 / 365.25  # Assume 30 days average to expiry for filtering
    sigma = current_price * annual_volatility * (time_to_expiry ** 0.5)
    
    lower_bound = current_price - (sigma_multiplier * sigma)
    upper_bound = current_price + (sigma_multiplier * sigma)
    
    filtered_instruments = []
    for instrument in instruments:
        if instrument.get('type', '').lower() == 'option' and instrument.get('base') == coin.upper():
            strike = instrument.get('strike')
            if strike is not None:
                try:
                    strike_float = float(strike)
                    if lower_bound <= strike_float <= upper_bound:
                        filtered_instruments.append(instrument)
                except (ValueError, TypeError):
                    continue
    
    return filtered_instruments

def enrich_instrument_data_with_tickers(instruments: List[Dict[str, Any]], coin: str, max_instruments: int = None, current_price: float = None, use_sigma_filtering: bool = True, sigma_multiplier: float = 2.0) -> List[Dict[str, Any]]:
    enriched_data = []
    # Since instruments are now pre-filtered by coin, we can use them directly
    option_instruments = [
        instr for instr in instruments 
        if instr.get('type', '').lower() == 'option' and instr.get('base') == coin.upper()
    ]
    
    # Apply sigma filtering to focus on near-the-money options
    if use_sigma_filtering and current_price is not None:
        original_count = len(option_instruments)
        option_instruments = filter_instruments_by_sigma_range(option_instruments, coin, current_price, sigma_multiplier)
        filtered_count = len(option_instruments)
        if original_count > filtered_count:
            st.info(f"{sigma_multiplier}σ filtering: {filtered_count} options within {sigma_multiplier}σ of ${current_price:,.2f} (filtered from {original_count} total)")
    
    # Sort by strike price proximity to current price for better relevance
    # This ensures the most relevant options are processed first
    if current_price is not None:
        def strike_distance(instrument):
            strike = instrument.get('strike')
            if strike is not None:
                try:
                    return abs(float(strike) - current_price)
                except (ValueError, TypeError):
                    return float('inf')
            return float('inf')
        
        option_instruments.sort(key=strike_distance)
        st.info(f"Processing {len(option_instruments)} {coin} options sorted by proximity to current price (${current_price:,.2f}).")
    
    total_options = len(option_instruments)
    if total_options == 0:
        st.warning(f"No option instruments found for {coin}.")
        return []
    
    # Add index to instruments for ordering results
    for i, instr in enumerate(option_instruments):
        instr['_index'] = i
    
    progress_text = st.empty(); progress_bar = st.progress(0)
    progress_text.text(f"Fetching Ticker Data for {coin}: {total_options} instruments using {MAX_WORKERS} parallel workers...")
    
    # Use ThreadPoolExecutor for parallel fetching
    results = [None] * total_options
    completed_count = 0
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_index = {
            executor.submit(fetch_ticker_for_instrument, instr): instr['_index'] 
            for instr in option_instruments
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_index):
            try:
                index, enriched_instrument = future.result()
                results[index] = enriched_instrument
                completed_count += 1
                
                # Update progress
                progress_text.text(f"Fetching Ticker Data for {coin}: {completed_count}/{total_options} completed...")
                progress_bar.progress(completed_count / total_options)
                
            except Exception as e:
                index = future_to_index[future]
                logging.error(f"Error processing instrument at index {index}: {e}")
                completed_count += 1
                progress_bar.progress(completed_count / total_options)
    
    # Filter out None results and clean up temporary index
    enriched_data = []
    for result in results:
        if result is not None:
            result.pop('_index', None)  # Remove temporary index
            enriched_data.append(result)
    
    progress_text.text(f"Enrichment complete for {len(enriched_data)} {coin} options using parallel processing.")
    return enriched_data

# ==============================================================================
# CALCULATION & ANALYSIS FUNCTIONS
# ==============================================================================
def get_all_future_expiries_from_data(coin: str, instruments_list: List[Dict]) -> List[str]:
    expiry_dates = set(); now_utc = dt.datetime.now(dt.timezone.utc)
    # Deribit format: BTC-25JAN25-45000-C or BTC-25JAN25-45000-P
    date_pattern = re.compile(rf"^{re.escape(coin.upper())}-(\d{{2}}[A-Z]{{3}}\d{{2}})-\d+-[CP]$")
    for instr in instruments_list:
        if instr.get('type', '').lower() == 'option' and instr.get('base') == coin.upper():
            instrument_name = instr.get('instrument_name', '')
            match = date_pattern.match(instrument_name)
            if match:
                try:
                    expiry_dt_obj = dt.datetime.strptime(match.group(1), "%d%b%y").replace(hour=8, minute=0, tzinfo=dt.timezone.utc)
                    if expiry_dt_obj > now_utc: expiry_dates.add(match.group(1))
                except ValueError: pass
    return sorted(list(expiry_dates), key=lambda d: dt.datetime.strptime(d, "%d%b%y"))

def _calculate_dte(expiry_str: str, current_date_utc: dt.datetime) -> Optional[float]:
    try:
        expiry_dt_obj = dt.datetime.strptime(expiry_str, "%d%b%y").replace(hour=8, minute=0, tzinfo=dt.timezone.utc)
        if expiry_dt_obj <= current_date_utc: return 0.0
        time_to_expiry = expiry_dt_obj - current_date_utc
        return time_to_expiry.days + (time_to_expiry.seconds / (24 * 3600))
    except ValueError: return None

def calculate_custom_rsi(prices_series: pd.Series, period: int = 14) -> pd.Series:
    if len(prices_series) < period + 1: return pd.Series(dtype=float, index=prices_series.index)
    delta = prices_series.diff(1); gain = delta.where(delta > 0, 0.0); loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean(); avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9); return 100.0 - (100.0 / (1.0 + rs))

def add_indicators_to_df(df: pd.DataFrame, price_col: str = 'mark_price_close', rsi_period: int = 14, rsi_col_name: str = 'rsi'):
    if df.empty or price_col not in df.columns: return df
    df[rsi_col_name] = calculate_custom_rsi(df[price_col], period=rsi_period)
    if 'macd' not in df.columns:
        ema_short = df[price_col].ewm(span=12, adjust=False).mean(); ema_long = df[price_col].ewm(span=26, adjust=False).mean()
        df['macd'] = ema_short - ema_long; df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    return df

def calculate_annualized_hv(daily_prices: pd.Series, window: int = 30) -> Optional[float]:
    if len(daily_prices.dropna()) < window: return None
    log_returns = np.log(daily_prices / daily_prices.shift(1)).dropna()
    return log_returns.std() * np.sqrt(365)

def get_atm_iv_and_hist_ivs(all_instruments: List[Dict], spot_price: float, now_utc: dt.datetime, coin_symbol: str, target_dte: int = 30) -> Tuple[Optional[float], List[float]]:
    if not all_instruments or not pd.notna(spot_price): return None, []
    candidate_options = []
    dte_tolerance = 7; max_tolerance = 21
    while not candidate_options and dte_tolerance <= max_tolerance:
        for instr in all_instruments:
            if not instr.get('instrument_name', '').startswith(f"{coin_symbol.upper()}-"): continue
            if instr.get('type', '').lower() != 'option' or pd.isna(instr.get('iv')): continue
            name_parts = instr['instrument_name'].split('-')
            if len(name_parts) != 4: continue
            expiry_str = name_parts[1]
            dte = _calculate_dte(expiry_str, now_utc)
            if dte is None or not (abs(dte - target_dte) <= dte_tolerance): continue
            try:
                strike = float(name_parts[2]); iv_val = float(instr.get('iv'))
                # Deribit returns IV as percentage (e.g., 80.43 for 80.43%)
                # Convert to decimal if it looks like a percentage (> 1.0)
                processed_iv = iv_val / 100.0 if iv_val > 1.0 else iv_val
                if processed_iv > 0: candidate_options.append({'strike': strike, 'iv': processed_iv, 'spot_diff_abs': abs(strike - spot_price), 'dte_diff_abs': abs(dte - target_dte), 'dte': dte})
            except (ValueError, TypeError): continue
        if not candidate_options and dte_tolerance < max_tolerance: dte_tolerance += 7
        else: break
    if not candidate_options: return None, []
    candidate_options.sort(key=lambda x: (x['spot_diff_abs'], x['dte_diff_abs']))
    best_candidate = candidate_options[0]; current_atm_iv = best_candidate['iv']
    past_ivs = list(np.random.normal(loc=current_atm_iv, scale=0.05, size=29)) + [current_atm_iv] if current_atm_iv else []
    return current_atm_iv, past_ivs

def calculate_ivr(current_iv: float, past_iv_series: List[float]) -> Optional[float]:
    if not past_iv_series: return None
    min_iv = min(past_iv_series); max_iv = max(past_iv_series)
    return (current_iv - min_iv) / (max_iv - min_iv) if max_iv > min_iv else 0.0

def score_cash_secured_put_candidate(option_data: pd.Series, current_spot_price: float, rsi_24_hour: float, rsi_14_hour: float, weights: Optional[Dict[str, float]] = None) -> float:
    """Score cash-secured put candidates based on premium, delta, and theta."""
    required_cols = ['mark_price', 'strike', 'delta_bs', 'iv_api', 'T_years', 'theta_bs_daily_usd']
    if not all(col in option_data.index and pd.notna(option_data[col]) for col in required_cols) or current_spot_price <= 0: return -float('inf')
    if weights is None: weights = {'premium_pct_spot': 0.40, 'delta_target_proximity': 0.30, 'theta_benefit_daily_usd': 0.20}
    premium = option_data['mark_price']; strike = option_data['strike']
    # Filter out options with DTE <= 0 (not tradeable)
    dte_days = option_data['T_years'] * 365
    if strike >= current_spot_price or option_data['option_type'].upper() != 'P' or premium <= 0 or dte_days <= 0: return -float('inf')
    premium_pct_spot = (premium / current_spot_price) * 100
    rsi_adjustment = 1.0
    if max(rsi_24_hour, rsi_14_hour) > 65.0: rsi_adjustment = 1.15  # Higher premium when bullish
    elif min(rsi_24_hour, rsi_14_hour) < 35.0: rsi_adjustment = 0.85  # Lower premium when bearish
    score = weights.get('premium_pct_spot', 0) * premium_pct_spot * rsi_adjustment
    
    # Bonus for options with premium around 1% of spot price (0.8% to 1.2%)
    if 0.8 <= premium_pct_spot <= 1.2:
        score += weights.get('premium_pct_spot', 0) * 20  # 20 point bonus for ideal premium range
    
    delta = abs(option_data['delta_bs']); target_delta_min = 0.20; target_delta_max = 0.80  # Use absolute value for puts
    if target_delta_min <= delta <= target_delta_max:
        # Give higher scores to lower deltas (further OTM puts)
        if delta < 0.30:
            # Bonus for low delta options (further OTM)
            delta_bonus = (0.30 - delta) / 0.30 * 50  # Up to 50 point bonus
            score += weights.get('delta_target_proximity', 0) * (100 + delta_bonus)
        else:
            # Standard scoring for higher delta options
            ideal_delta = (target_delta_min + target_delta_max) / 2
            score += weights.get('delta_target_proximity', 0) * max(0, (1 - abs(delta - ideal_delta) / (ideal_delta - target_delta_min))) * 100
    else: return -float('inf')
    
    theta_daily_val = option_data['theta_bs_daily_usd']
    if theta_daily_val < 0: score += weights.get('theta_benefit_daily_usd', 0) * (-theta_daily_val) * 100
    else: return -float('inf')
    return score

def score_covered_call_candidate(option_data: pd.Series, current_spot_price: float, rsi_24_hour: float, rsi_14_hour: float, weights: Optional[Dict[str, float]] = None) -> float:
    required_cols = ['mark_price', 'strike', 'delta_bs', 'iv_api', 'T_years', 'theta_bs_daily_usd']
    if not all(col in option_data.index and pd.notna(option_data[col]) for col in required_cols) or current_spot_price <= 0: return -float('inf')
    if weights is None: weights = {'premium_pct_spot': 0.40, 'delta_target_proximity': 0.30, 'theta_benefit_daily_usd': 0.20}
    premium = option_data['mark_price']; strike = option_data['strike']
    # Filter out options with DTE <= 0 (not tradeable)
    dte_days = option_data['T_years'] * 365
    if strike <= current_spot_price or option_data['option_type'].upper() != 'C' or premium <= 0 or dte_days <= 0: return -float('inf')
    premium_pct_spot = (premium / current_spot_price) * 100
    rsi_adjustment = 1.0
    if max(rsi_24_hour, rsi_14_hour) > 65.0: rsi_adjustment = 1.15
    elif min(rsi_24_hour, rsi_14_hour) < 35.0: rsi_adjustment = 0.85
    score = weights.get('premium_pct_spot', 0) * premium_pct_spot * rsi_adjustment
    
    # Bonus for options with premium around 1% of spot price (0.8% to 1.2%)
    if 0.8 <= premium_pct_spot <= 1.2:
        score += weights.get('premium_pct_spot', 0) * 20  # 20 point bonus for ideal premium range
    delta = option_data['delta_bs']; target_delta_min = 0.20; target_delta_max = 0.80
    if target_delta_min <= delta <= target_delta_max:
        # Give higher scores to lower deltas (further OTM options)
        # Delta < 0.30 gets bonus score, with 0.15-0.25 being ideal
        if delta < 0.30:
            # Bonus for low delta options (further OTM)
            delta_bonus = (0.30 - delta) / 0.30 * 50  # Up to 50 point bonus
            score += weights.get('delta_target_proximity', 0) * (100 + delta_bonus)
        else:
            # Standard scoring for higher delta options
            ideal_delta = (target_delta_min + target_delta_max) / 2
            score += weights.get('delta_target_proximity', 0) * max(0, (1 - abs(delta - ideal_delta) / (ideal_delta - target_delta_min))) * 100
    else: return -float('inf')
    theta_daily_val = option_data['theta_bs_daily_usd']
    if theta_daily_val < 0: score += weights.get('theta_benefit_daily_usd', 0) * (-theta_daily_val) * 100
    else: return -float('inf')
    return score

def cc_finder_calculate_macd_pandas(prices_arr, short_period=12, long_period=26, signal_period=9):
    prices_series = pd.Series(prices_arr)
    if len(prices_series) < long_period + signal_period: return 0, 0, False
    ema_short = prices_series.ewm(span=short_period, adjust=False).mean(); ema_long = prices_series.ewm(span=long_period, adjust=False).mean()
    macd_line = ema_short - ema_long; signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    if pd.isna(macd_line.iloc[-1]) or pd.isna(signal_line.iloc[-1]): return 0, 0, False
    return macd_line.iloc[-1], signal_line.iloc[-1], macd_line.iloc[-1] > signal_line.iloc[-1]

# ==============================================================================
# VISUALIZATION FUNCTIONS
# ==============================================================================
def calculate_market_wide_delta_profile(analyzers: Dict[str, 'ExpiryVegaAnalyzer']) -> pd.DataFrame:
    """Calculate market-wide delta sensitivity profile showing how MM hedge requirements change with price."""
    if not analyzers: return pd.DataFrame()
    
    # Get all options data from all analyzers
    all_options_data = []
    for analyzer in analyzers.values():
        if not analyzer.get_analysis_df().empty:
            df = analyzer.get_analysis_df()
            if 'strike' in df.columns and 'option_type' in df.columns and 'open_interest' in df.columns:
                df['expiry'] = analyzer.expiry_str_url
                df['ttm'] = analyzer.current_ttm
                all_options_data.append(df)
    
    if not all_options_data:
        return pd.DataFrame()
    
    combined_df = pd.concat(all_options_data, ignore_index=True)
    
    # Filter for options with valid data
    valid_options = combined_df.dropna(subset=['strike', 'option_type', 'open_interest', 'iv_api'])
    valid_options = valid_options[valid_options['open_interest'] > 0]
    
    if valid_options.empty:
        return pd.DataFrame()
    
    # Create price scenarios
    current_price = valid_options['strike'].median()  # Use median strike as proxy for current price
    price_scenarios = np.linspace(current_price * 0.85, current_price * 1.15, 31)
    
    profile_data = []
    debug_info = []  # For debugging
    
    for spot_price in price_scenarios:
        total_delta_exposure = 0
        total_gamma_exposure = 0
        
        for _, option in valid_options.iterrows():
            try:
                # Calculate Greeks for this spot price
                from scipy.stats import norm as scipy_norm
                
                S = spot_price
                K = option['strike']
                T = option['ttm']
                r = 0.05  # Risk-free rate
                sigma = float(option['iv_api'])
                option_type = option['option_type']
                oi = float(option['open_interest'])
                
                if T <= 1e-9:
                    delta = 1.0 if S > K else (0.5 if S == K else 0.0) if option_type == 'C' else (-1.0 if S < K else (-0.5 if S == K else 0.0))
                    gamma = 0.0
                else:
                    if sigma <= 1e-6: sigma = 1e-6
                    sigma_T_sqrt = sigma * np.sqrt(T)
                    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma_T_sqrt + 1e-9)
                    d2 = d1 - sigma_T_sqrt
                    n_prime_d1 = scipy_norm.pdf(d1)
                    
                    if option_type == 'C':
                        delta = scipy_norm.cdf(d1)
                    elif option_type == 'P':
                        delta = scipy_norm.cdf(d1) - 1
                    else:
                        continue
                    
                    gamma = n_prime_d1 / (S * sigma_T_sqrt + 1e-9)
                
                # MM is short options, so hedge requirement is -delta * OI
                delta_contribution = -delta * oi
                gamma_contribution = -gamma * oi
                
                total_delta_exposure += delta_contribution
                total_gamma_exposure += gamma_contribution
                
                # Debug: Collect info for first few options
                if len(debug_info) < 5:
                    debug_info.append({
                        'spot_price': spot_price,
                        'strike': K,
                        'option_type': option_type,
                        'ttm': T,
                        'iv': sigma,
                        'oi': oi,
                        'delta': delta,
                        'gamma': gamma,
                        'delta_contrib': delta_contribution,
                        'gamma_contrib': gamma_contribution
                    })
                
            except Exception as e:
                continue
        
        profile_data.append({
            'spot_price_scenario': spot_price,
            'required_mm_hedge_coin': total_delta_exposure,
            'gamma_exposure': total_gamma_exposure
        })
    
    # Attach debug info to the function for debugging
    calculate_market_wide_delta_profile.debug_info = debug_info
    
    return pd.DataFrame(profile_data)

def plot_market_wide_delta_profile(df: pd.DataFrame, current_spot: float, coin: str):
    """Plots the market-wide delta sensitivity profile showing how hedge requirements change with price."""
    if df.empty:
        st.info("Market-Wide Delta Profile data not available.")
        return

    st.markdown(f"#### Market-Wide MM Delta Sensitivity - {coin}")
    st.caption("*Shows how MM hedge requirements change with spot price movements*")

    # Create a line chart instead of area chart for better visibility of the curve
    line_chart = alt.Chart(df).mark_line(
        color='darkred',
        strokeWidth=3
    ).encode(
        x=alt.X('spot_price_scenario:Q', title='Spot Price Scenario ($)', axis=alt.Axis(format='$,.0f', labelAngle=0)),
        y=alt.Y('required_mm_hedge_coin:Q', title=f'MM Delta Hedge Required ({coin})', axis=alt.Axis(format=",.0f"), scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('spot_price_scenario:Q', format='$,.0f', title='Spot Price'),
            alt.Tooltip('required_mm_hedge_coin:Q', format=',.0f', title=f'MM Hedge Required ({coin})'),
            alt.Tooltip('gamma_exposure:Q', format=',.0f', title='Gamma Exposure')
        ]
    )
    
    point_chart = alt.Chart(df).mark_point(
        color='darkred',
        size=50
    ).encode(
        x=alt.X('spot_price_scenario:Q', title='Spot Price Scenario ($)', axis=alt.Axis(format='$,.0f', labelAngle=0)),
        y=alt.Y('required_mm_hedge_coin:Q', title=f'MM Delta Hedge Required ({coin})', axis=alt.Axis(format=",.0f"), scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('spot_price_scenario:Q', format='$,.0f', title='Spot Price'),
            alt.Tooltip('required_mm_hedge_coin:Q', format=',.0f', title=f'MM Hedge Required ({coin})'),
            alt.Tooltip('gamma_exposure:Q', format=',.0f', title='Gamma Exposure')
        ]
    )

    # Current spot price line
    spot_rule = alt.Chart(pd.DataFrame({'spot': [current_spot]})).mark_rule(
        color='blue', 
        strokeDash=[5, 5], 
        strokeWidth=2
    ).encode(x='spot:Q')

    # Combine all elements
    chart = (line_chart + point_chart + spot_rule).properties(
        title=f"MM Delta Sensitivity Profile - {coin}",
        height=400
    ).interactive()

    st.altair_chart(chart, use_container_width=True, theme="streamlit")
    
    # Add interpretation
    if not df.empty:
        # Find the closest price scenario to current spot
        df['price_diff'] = abs(df['spot_price_scenario'] - current_spot)
        closest_row = df.loc[df['price_diff'].idxmin()]
        current_hedge = closest_row['required_mm_hedge_coin']
        st.info(f"**Current MM Hedge Required**: {current_hedge:,.0f} {coin} | **Interpretation**: {'MMs need to SELL' if current_hedge < 0 else 'MMs need to BUY'} {coin} to hedge positions")

def calculate_public_positioning_profile(analyzers: Dict[str, 'ExpiryVegaAnalyzer']) -> pd.DataFrame:
    """Calculate public positioning by inverting MM delta sensitivity profile."""
    # Use the same logic as MM delta profile but invert the results
    mm_profile = calculate_market_wide_delta_profile(analyzers)
    if mm_profile.empty:
        return pd.DataFrame()
    
    # Invert MM positioning to get public positioning
    public_profile = mm_profile.copy()
    public_profile['public_position_coin'] = -mm_profile['required_mm_hedge_coin']
    public_profile['public_gamma_exposure'] = -mm_profile['gamma_exposure']
    
    return public_profile

def plot_public_positioning_profile(df: pd.DataFrame, current_spot: float, coin: str):
    """Plots the public positioning sensitivity profile showing how public positions change with price."""
    if df.empty:
        st.info("Public Positioning data not available.")
        return

    st.markdown(f"#### Public Positioning Sensitivity - {coin}")
    st.caption("*Shows how public net positions change with spot price movements*")

    # Create a line chart showing public positioning sensitivity
    line_chart = alt.Chart(df).mark_line(
        color='darkgreen',
        strokeWidth=3
    ).encode(
        x=alt.X('spot_price_scenario:Q', title='Spot Price Scenario ($)', axis=alt.Axis(format='$,.0f', labelAngle=0)),
        y=alt.Y('public_position_coin:Q', title=f'Public Net Position ({coin})', axis=alt.Axis(format=",.0f"), scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('spot_price_scenario:Q', format='$,.0f', title='Spot Price'),
            alt.Tooltip('public_position_coin:Q', format=',.0f', title=f'Public Position ({coin})'),
            alt.Tooltip('public_gamma_exposure:Q', format=',.0f', title='Public Gamma Exposure')
        ]
    )
    
    point_chart = alt.Chart(df).mark_point(
        color='darkgreen',
        size=50
    ).encode(
        x=alt.X('spot_price_scenario:Q', title='Spot Price Scenario ($)', axis=alt.Axis(format='$,.0f', labelAngle=0)),
        y=alt.Y('public_position_coin:Q', title=f'Public Net Position ({coin})', axis=alt.Axis(format=",.0f"), scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('spot_price_scenario:Q', format='$,.0f', title='Spot Price'),
            alt.Tooltip('public_position_coin:Q', format=',.0f', title=f'Public Position ({coin})'),
            alt.Tooltip('public_gamma_exposure:Q', format=',.0f', title='Public Gamma Exposure')
        ]
    )

    # Current spot price line
    spot_rule = alt.Chart(pd.DataFrame({'spot': [current_spot]})).mark_rule(
        color='blue', 
        strokeDash=[5, 5], 
        strokeWidth=2
    ).encode(x='spot:Q')

    # Combine all elements
    chart = (line_chart + point_chart + spot_rule).properties(
        title=f"Public Positioning Sensitivity - {coin}",
        height=400
    ).interactive()

    st.altair_chart(chart, use_container_width=True, theme="streamlit")
    
    # Add interpretation
    if not df.empty:
        # Find the closest price scenario to current spot
        df['price_diff'] = abs(df['spot_price_scenario'] - current_spot)
        closest_row = df.loc[df['price_diff'].idxmin()]
        current_position = closest_row['public_position_coin']
        sentiment = "BULLISH" if current_position > 0 else "BEARISH" if current_position < 0 else "NEUTRAL"
        st.info(f"**Current Public Position**: {current_position:,.0f} {coin} | **Sentiment**: {sentiment} | **Interpretation**: Public is {'net LONG' if current_position > 0 else 'net SHORT' if current_position < 0 else 'NEUTRAL'}")

def plot_enhanced_compass(term_structure_df: pd.DataFrame):
    col1, col2 = st.columns([2, 1])
    with col1:
        if term_structure_df.empty or 'atm_iv' not in term_structure_df.columns or 'skew_rr_vol_diff' not in term_structure_df.columns:
            st.info("Compass data not available to plot."); return
        df_plot = term_structure_df[['expiry_date', 'ttm_days', 'atm_iv', 'skew_rr_vol_diff']].copy().dropna()
        if df_plot.empty: st.info("No expiries with both ATM IV and Skew data."); return
        points = alt.Chart(df_plot).mark_point(size=120, filled=True, opacity=0.9, stroke='white', strokeWidth=0.5).encode(x=alt.X('skew_rr_vol_diff:Q', title='Skew (Call IV - Put IV)', axis=alt.Axis(format='%')), y=alt.Y('atm_iv:Q', title='ATM Implied Volatility', axis=alt.Axis(format='%')), color=alt.Color('ttm_days:Q', scale=alt.Scale(scheme='viridis'), legend=alt.Legend(title="DTE")), tooltip=[alt.Tooltip('expiry_date:N', title='Expiry'), alt.Tooltip('ttm_days:Q', format='.0f', title='DTE'), alt.Tooltip('atm_iv:Q', format='.2%', title='ATM IV'), alt.Tooltip('skew_rr_vol_diff:Q', format='.2%', title='Skew')])
        text_labels = points.mark_text(align='left', baseline='middle', dx=10, fontSize=11).encode(text='expiry_date:N', color=alt.value('white'))
        y_center = df_plot['atm_iv'].median()
        hline = alt.Chart(pd.DataFrame({'y': [y_center]})).mark_rule(strokeDash=[3, 3], color='gray').encode(y='y')
        vline = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(strokeDash=[3, 3], color='gray').encode(x='x')
        chart = (hline + vline + points + text_labels).properties(title={"text": "🧭 Options Insight Compass", "anchor": "start"}, height=350).interactive()
        st.altair_chart(chart, use_container_width=True, theme="streamlit")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### How to Read the Compass:")
        st.markdown("""- **Top-Right (High Vol, Bullish Skew):** Market expects high volatility with an upside bias. *Strategies: Buy Calls, Sell Put Spreads.*\n- **Top-Left (High Vol, Bearish Skew):** Market expects high volatility with a downside bias. *Strategies: Buy Puts, Sell Call Spreads.*\n- **Bottom-Left (Low Vol, Bearish Skew):** Market expects low volatility with a downside bias. *Strategies: Sell Straddles/Strangles, Covered Calls.*\n- **Bottom-Right (Low Vol, Bullish Skew):** Market expects low volatility with an upside bias. *Strategies: Sell Puts, Covered Calls.*""")

def plot_expiry_analysis(df_analysis: pd.DataFrame, expiry_str: str, current_spot: Optional[float], historical_hv: Optional[float], market_exposure_data: Dict[str, Any], mm_delta_profile_df: pd.DataFrame, mm_vega_profile_df: pd.DataFrame, coin: str):
    """Generates a comprehensive, tabbed dashboard for a single options expiry."""
    if df_analysis.empty or current_spot is None:
        st.info(f"Not enough data to generate plots for {expiry_str}.")
        return

    st.markdown(f"#### Market Exposure Summary for {expiry_str}")
    col1, col2, col3, col4 = st.columns(4)
    total_gex = market_exposure_data.get('total_gex_usd_per_1pct_spot_move')
    net_mm_delta = market_exposure_data.get('total_net_mm_delta_hedge_coin')
    net_mm_theta = market_exposure_data.get('total_mm_theta_pnl_net_daily_usd')
    total_vega = mm_vega_profile_df['total_mm_vega_coin_per_1pct_iv'].sum() if not mm_vega_profile_df.empty else None

    col1.metric("Total GEX (USD / 1% Spot Move)", f"${total_gex:,.0f}" if pd.notna(total_gex) else "N/A")
    col2.metric(f"Net MM Delta Hedge ({coin})", f"{net_mm_delta:,.2f}" if pd.notna(net_mm_delta) else "N/A")
    col3.metric("Net MM Daily Theta (USD)", f"${net_mm_theta:,.0f}" if pd.notna(net_mm_theta) else "N/A")
    col4.metric(f"Net MM Vega ({coin} / 1% IV)", f"{total_vega:,.2f}" if pd.notna(total_vega) else "N/A")

    tab1, tab2, tab3 = st.tabs(["💵 MM Hedging & Exposure", "📈 Volatility & Value Analysis", "📉 Greeks"])

    with tab1:
        charts_to_display = []
        if not mm_delta_profile_df.empty:
            plot_df = mm_delta_profile_df.copy()
            plot_df['required_mm_hedge_usd'] = plot_df['required_mm_hedge_coin'] * plot_df['spot_price_scenario']
            gradient_area = alt.Chart(plot_df).mark_area(line={'color':'darkred', 'size': 2.0}, opacity=0.7, color=alt.Gradient(gradient='linear', stops=[alt.GradientStop(color='lightcoral', offset=0), alt.GradientStop(color='white', offset=0.5), alt.GradientStop(color='lightseagreen', offset=1)], x1=1, x2=1, y1=1, y2=0)).encode(x=alt.X('spot_price_scenario:Q', title='Spot Price Scenario ($)', axis=alt.Axis(format='$,.0f')), y=alt.Y('required_mm_hedge_usd:Q', title='Required MM Hedge (USD)', axis=alt.Axis(format="$,.0f")), tooltip=[alt.Tooltip('spot_price_scenario:Q', format='$,.0f', title='Spot'), alt.Tooltip('required_mm_hedge_usd:Q', format='$,.0f', title='Hedge (USD)'), alt.Tooltip('required_mm_hedge_coin:Q', format='.4f', title=f'Hedge ({coin})')])
            spot_rule_delta = alt.Chart(pd.DataFrame({'spot': [current_spot]})).mark_rule(color='red', strokeDash=[3,3]).encode(x='spot:Q')
            charts_to_display.append((gradient_area + spot_rule_delta).properties(title={"text": ["MM Delta Hedging Profile (per-expiry)"], "anchor": "start"}).interactive())
        gex_df = market_exposure_data.get('gex_profile_df')
        if gex_df is not None and not gex_df.empty:
            gex_chart_obj = alt.Chart(gex_df).mark_bar().encode(x=alt.X('strike:Q', title='Strike', axis=alt.Axis(format='$,.0f')), y=alt.Y('gex_usd_per_1pct_spot_move:Q', title='GEX (USD)'), tooltip=['strike:Q', alt.Tooltip('gex_usd_per_1pct_spot_move:Q', format='$,.0f')], color=alt.condition(alt.datum.gex_usd_per_1pct_spot_move > 0, alt.value('#2ca02c'), alt.value('#d62728'))).properties(title="Gamma Exposure by Strike")
            spot_rule_gex = alt.Chart(pd.DataFrame({'spot': [current_spot]})).mark_rule(color='blue', strokeDash=[3,3]).encode(x='spot:Q')
            charts_to_display.append((gex_chart_obj + spot_rule_gex).interactive())
        if not charts_to_display: st.info("No Market Maker exposure data available for this expiry.")
        else:
            cols = st.columns(len(charts_to_display));
            for i, chart in enumerate(charts_to_display):
                with cols[i]: st.altair_chart(chart, use_container_width=True, theme="streamlit")

    with tab2:
        spot_rule = alt.Chart(pd.DataFrame({'spot': [current_spot]})).mark_rule(color='blue', strokeDash=[3, 3], size=1.5).encode(x='spot:Q')
        charts_made = 0
        if 'vrp' in df_analysis.columns and df_analysis['vrp'].notna().any():
            st.markdown("##### Volatility Risk Premium (VRP = IV - HV)")
            vrp_chart = alt.Chart(df_analysis).mark_bar().encode(x=alt.X('strike:Q', title="Strike", axis=alt.Axis(format='$,.0f')), y=alt.Y('vrp:Q', title="VRP (IV - HV)", axis=alt.Axis(format='.1%')), color=alt.condition(alt.datum.vrp > 0, alt.value('green'), alt.value('red')), tooltip=['strike:Q', alt.Tooltip('vrp:Q', format='.2%'), 'option_type']).properties(title=f"VRP (Market IV vs {historical_hv:.1%} HV)")
            st.altair_chart((vrp_chart + spot_rule).interactive(), use_container_width=True, theme="streamlit")
            charts_made += 1

        if 'svi_mispricing_raw' in df_analysis.columns and df_analysis['svi_mispricing_raw'].notna().any():
            st.markdown("##### SVI Raw & Dollar Mispricing")
            misprice_raw_chart = alt.Chart(df_analysis).mark_bar().encode(x=alt.X('strike:Q', title="Strike", axis=alt.Axis(format='$,.0f')), y=alt.Y('svi_mispricing_raw:Q', title="SVI Raw Misprice (Vol %)", axis=alt.Axis(format='.1%')), color=alt.condition(alt.datum.svi_mispricing_raw > 0, alt.value('lightgreen'), alt.value('salmon')), tooltip=['strike:Q', alt.Tooltip('svi_mispricing_raw:Q', format='.2%')]).properties(title="SVI Raw Mispricing (Market IV vs Model IV)")
            st.altair_chart((misprice_raw_chart + spot_rule).interactive(), use_container_width=True, theme="streamlit")
            
            if 'svi_mispricing_dollar' in df_analysis.columns and df_analysis['svi_mispricing_dollar'].notna().any():
                misprice_dollar_chart = alt.Chart(df_analysis).mark_bar().encode(x=alt.X('strike:Q', title="Strike", axis=alt.Axis(format='$,.0f')), y=alt.Y('svi_mispricing_dollar:Q', title="SVI Dollar Misprice ($)", axis=alt.Axis(format='$,.2f')), color=alt.condition(alt.datum.svi_mispricing_dollar > 0, alt.value('green'), alt.value('red')), tooltip=['strike:Q', alt.Tooltip('svi_mispricing_dollar:Q', format='$,.2f')]).properties(title="SVI Dollar Mispricing (Misprice x Vega)")
                st.altair_chart((misprice_dollar_chart + spot_rule).interactive(), use_container_width=True, theme="streamlit")
            charts_made += 1
            
        if charts_made == 0:
            st.info("No Volatility or Value analysis data available for this expiry.")

    with tab3:
        c1_t3, c2_t3 = st.columns(2); charts_in_c1 = 0; charts_in_c2 = 0
        with c1_t3:
            if df_analysis['iv_api'].notna().any():
                st.markdown("##### Implied Volatility Smile")
                smile_data = df_analysis[['strike', 'iv_api', 'model_iv', 'option_type']].copy().dropna(subset=['iv_api'])
                points = alt.Chart(smile_data).mark_point(filled=True, size=60).encode(x=alt.X('strike:Q', title='Strike', scale=alt.Scale(zero=False), axis=alt.Axis(format='$,.0f')), y=alt.Y('iv_api:Q', title='Implied Volatility', scale=alt.Scale(zero=False), axis=alt.Axis(format='.0%')), color='option_type:N', tooltip=['strike:Q', alt.Tooltip('iv_api:Q', format='.2%'), 'option_type:N'])
                final_chart = points
                if 'model_iv' in smile_data.columns and smile_data['model_iv'].notna().any():
                    fitted_line = alt.Chart(smile_data).mark_line(color='orange', strokeDash=[5,5]).encode(x='strike:Q', y=alt.Y('model_iv:Q', title='Implied Volatility'))
                    final_chart = fitted_line + points
                spot_rule_smile = alt.Chart(pd.DataFrame({'spot': [current_spot]})).mark_rule(color='red', strokeDash=[3,3]).encode(x='spot:Q')
                st.altair_chart((final_chart + spot_rule_smile).interactive(), use_container_width=True, theme="streamlit"); charts_in_c1 += 1
            if not mm_vega_profile_df.empty:
                st.markdown("##### MM Vega Profile")
                vega_chart = alt.Chart(mm_vega_profile_df).mark_bar(color='teal').encode(x=alt.X('strike:Q', title='Strike', axis=alt.Axis(format='$,.0f')), y=alt.Y('total_mm_vega_coin_per_1pct_iv:Q', title=f'MM Vega Exposure ({coin})'), tooltip=['strike:Q', 'total_mm_vega_coin_per_1pct_iv:Q']).properties(title="Vega Exposure by Strike")
                st.altair_chart(vega_chart.interactive(), use_container_width=True, theme="streamlit"); charts_in_c1 += 1
        with c2_t3:
            if 'time_value' in df_analysis.columns and df_analysis['time_value'].notna().any():
                st.markdown("##### Time Value vs. Moneyness")
                time_value_chart = alt.Chart(df_analysis).mark_line().encode(x=alt.X('moneyness:Q', title="Moneyness (Strike / Spot)", axis=alt.Axis(format='.2f')), y=alt.Y('time_value:Q', title=f"Time Value (in {coin})"), color='option_type:N', tooltip=['strike:Q', 'time_value:Q', 'moneyness:Q']).properties(title="Time Value Curve")
                st.altair_chart(time_value_chart.interactive(), use_container_width=True, theme="streamlit"); charts_in_c2 += 1
            theta_df = market_exposure_data.get('theta_profile_df')
            if theta_df is not None and not theta_df.empty:
                st.markdown("##### MM Theta Profile")
                theta_df_melted = theta_df.melt(id_vars=['strike'], value_vars=['mm_theta_pnl_calls_strike', 'mm_theta_pnl_puts_strike'], var_name='source', value_name='theta_pnl_usd')
                theta_chart = alt.Chart(theta_df_melted).mark_bar().encode(x=alt.X('strike:Q', title='Strike', axis=alt.Axis(format='$,.0f')), y=alt.Y('sum(theta_pnl_usd):Q', title='MM Daily Theta P&L (USD)'), color=alt.Color('source:N', scale=alt.Scale(domain=['mm_theta_pnl_calls_strike', 'mm_theta_pnl_puts_strike'], range=['#1f77b4', '#ff7f0e']), legend=alt.Legend(title="Source")), tooltip=['strike:Q', 'sum(theta_pnl_usd):Q']).properties(title="Theta P&L by Strike")
                st.altair_chart(theta_chart.interactive(), use_container_width=True, theme="streamlit"); charts_in_c2 += 1
        if charts_in_c1 == 0 and charts_in_c2 == 0: st.info("No Greek data available for this expiry.")

class ExpiryVegaAnalyzer:
    def __init__(self, coin: str, expiry_date_str: str, perpetual_instrument_name: str, prefetched_spot_price: Optional[float] = None, global_hv: Optional[float] = None, latest_rsi_daily: float = 50.0, latest_rsi_hourly: float = 50.0, mm_delta_spot_range_pct: float = 0.10, mm_delta_spot_steps: int = 21):
        self.coin = coin.upper(); self.expiry_str_url = expiry_date_str; self.perpetual_instrument_name = perpetual_instrument_name
        try: self.expiry_datetime_obj: dt.datetime = dt.datetime.strptime(expiry_date_str, "%d%b%y").replace(hour=8, minute=0, tzinfo=dt.timezone.utc)
        except ValueError: logging.critical(f"Invalid expiry_date_str format: '{expiry_date_str}'."); raise
        self.risk_free_rate: float = RISK_FREE_RATE_GLOBAL; self.analysis_results_df: pd.DataFrame = pd.DataFrame(); self.smile_parameters: Dict[str, Optional[Any]] = {}; self.market_exposure_metrics: Dict[str, Any] = {}; self.mm_delta_hedging_profile_df: pd.DataFrame = pd.DataFrame(); self.mm_vega_profile_df: pd.DataFrame = pd.DataFrame(); self.mm_delta_spot_range_pct = mm_delta_spot_range_pct; self.mm_delta_spot_steps = mm_delta_spot_steps; self.current_spot_price: Optional[float] = prefetched_spot_price; self.global_hv: Optional[float] = global_hv; self.rsi_daily = latest_rsi_daily; self.rsi_hourly = latest_rsi_hourly; self.current_ttm: Optional[float] = None
        logging.info(f"ExpiryVegaAnalyzer initialized for {self.coin} expiry {self.expiry_str_url}")
    def _calculate_bs_greeks(self, S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        ot = option_type.upper()
        if T <= 1e-9:
            delta = 1.0 if S > K else (0.5 if S == K else 0.0) if ot == 'C' else (-1.0 if S < K else (-0.5 if S == K else 0.0))
            return delta, 0.0, 0.0, 0.0
        try:
            if sigma <= 1e-6: sigma = 1e-6
            sigma_T_sqrt = sigma * np.sqrt(T)
            d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma_T_sqrt + 1e-9)
            d2 = d1 - sigma_T_sqrt
            n_prime_d1 = scipy_norm.pdf(d1)
            if ot == 'C': delta = scipy_norm.cdf(d1); theta_annual = (- (S * n_prime_d1 * sigma) / (2 * np.sqrt(T) + 1e-9) - r * K * np.exp(-r * T) * scipy_norm.cdf(d2))
            elif ot == 'P': delta = scipy_norm.cdf(d1) - 1; theta_annual = (- (S * n_prime_d1 * sigma) / (2 * np.sqrt(T) + 1e-9) + r * K * np.exp(-r * T) * scipy_norm.cdf(-d2))
            else: return None, None, None, None
            gamma = n_prime_d1 / (S * sigma_T_sqrt + 1e-9); vega = S * n_prime_d1 * np.sqrt(T) / 100.0
            return delta, gamma, vega, theta_annual
        except Exception: return None, None, None, None
    def _fit_rsi_conditioned_svi(self, df: pd.DataFrame) -> pd.DataFrame:
        df['svi_mispricing_raw'] = np.nan; df['svi_mispricing_dollar'] = np.nan; df['model_iv'] = np.nan
        if df.empty or self.current_spot_price is None: return df
        otm_options = df[((df['option_type'] == 'C') & (df['strike'] >= self.current_spot_price)) | ((df['option_type'] == 'P') & (df['strike'] <= self.current_spot_price))].copy()
        if len(otm_options) < 5: logging.warning(f"SVI fit skipped for {self.expiry_str_url}: Not enough OTM options ({len(otm_options)})."); return df
        k = np.log(otm_options['strike'] / self.current_spot_price)
        market_iv = otm_options['iv_api']
        rsi_momentum_score = ((self.rsi_daily - 50) + (self.rsi_hourly - 50)) / 100.0
        rsi_skew_sensitivity = 0.2
        def svi_vol(params, k_log): a, b, rho, m, sigma = params; return a + b * (rho * (k_log - m) + np.sqrt((k_log - m)**2 + sigma**2))
        def objective(params):
            adjusted_rho = params[2] + (rsi_momentum_score * rsi_skew_sensitivity); adjusted_params = [params[0], params[1], adjusted_rho, params[3], params[4]]
            model_vols = svi_vol(adjusted_params, k)
            if np.any(model_vols < 0): return 1e9
            return np.sum((model_vols - market_iv)**2)
        initial_guess = [market_iv.mean(), 0.1, -0.5, 0.0, 0.1]
        bounds = [(0, 1), (0, None), (-0.99, 0.99), (k.min(), k.max()), (1e-3, None)]
        result = minimize(objective, initial_guess, bounds=bounds, method='L-BFGS-B')
        if result.success:
            fitted_params = result.x; adjusted_rho_final = fitted_params[2] + (rsi_momentum_score * rsi_skew_sensitivity)
            final_params = [fitted_params[0], fitted_params[1], adjusted_rho_final, fitted_params[3], fitted_params[4]]
            full_k = np.log(df['strike'] / self.current_spot_price)
            df['model_iv'] = svi_vol(final_params, full_k); df['svi_mispricing_raw'] = df['iv_api'] - df['model_iv']; df['svi_mispricing_dollar'] = df['svi_mispricing_raw'] * df['vega_bs_api_iv']
        else: logging.warning(f"SVI optimization failed for {self.expiry_str_url}: {result.message}")
        return df
    def run_analysis(self, instrument_names: List[str]):
        logging.info(f"--- Starting Analysis for Expiry: {self.expiry_str_url} ---")
        now_utc = dt.datetime.now(dt.timezone.utc); self.current_ttm = max(1e-9, (self.expiry_datetime_obj - now_utc).total_seconds() / (365.0 * 24 * 3600.0))
        if self.current_spot_price is None:
            ticker_perp = fetch_ticker(self.perpetual_instrument_name)
            if ticker_perp and ticker_perp.get("mark_price"): self.current_spot_price = float(ticker_perp["mark_price"])
            else: logging.error(f"CRITICAL: Failed to obtain spot price for {self.expiry_str_url}."); return
        # Process instruments in parallel
        results_list = []
        
        def process_instrument(name):
            """Process a single instrument and return results or None if invalid."""
            try:
                ticker = fetch_ticker(name)
                if not ticker: return None
                
                mp = ticker.get("mark_price"); iv = ticker.get("iv")
                # Convert to float and handle None/string values
                try:
                    mp = float(mp) if mp is not None else None
                    iv = float(iv) if iv is not None else None
                except (ValueError, TypeError):
                    return None
                if mp is None or mp <= 1e-6 or iv is None or iv <= 1e-6: return None
                
                try: 
                    parts = name.split('-'); strike = float(parts[2]); opt_type = parts[3].upper()
                except (IndexError, ValueError): 
                    return None
                if opt_type not in ['C', 'P']: return None
                
                greeks = self._calculate_bs_greeks(self.current_spot_price, strike, self.current_ttm, self.risk_free_rate, iv, opt_type)
                if greeks[0] is None: return None
                delta, gamma, vega, theta_annual = greeks
                intrinsic_value = max(0, self.current_spot_price - strike) if opt_type == 'C' else max(0, strike - self.current_spot_price)
                time_value = mp - intrinsic_value; moneyness = strike / self.current_spot_price
                vrp = iv - self.global_hv if self.global_hv is not None else np.nan
                
                # Convert open_interest to float
                open_interest = ticker.get("open_interest", 0.0)
                try:
                    open_interest = float(open_interest) if open_interest is not None else 0.0
                except (ValueError, TypeError):
                    open_interest = 0.0
                
                return {"instrument_name": name, "strike": strike, "option_type": opt_type, "mark_price": mp, "iv_api": iv, "open_interest": open_interest, "delta_bs": delta, "gamma_bs": gamma, "vega_bs_api_iv": vega, "theta_bs_daily_usd": theta_annual / 365.25 if theta_annual is not None else None, "T_years": self.current_ttm, "time_value": time_value, "moneyness": moneyness, "vrp": vrp}
            except Exception as e:
                logging.warning(f"Error processing instrument {name}: {e}")
                return None
        
        # Use ThreadPoolExecutor for parallel processing
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all tasks
            future_to_name = {executor.submit(process_instrument, name): name for name in instrument_names}
            
            # Collect results as they complete
            for future in as_completed(future_to_name):
                try:
                    result = future.result()
                    if result is not None:
                        results_list.append(result)
                except Exception as e:
                    name = future_to_name[future]
                    logging.warning(f"Error processing instrument {name}: {e}")
        if not results_list: logging.warning(f"No valid option data for {self.expiry_str_url}."); return
        self.analysis_results_df = pd.DataFrame(results_list)
        self.analysis_results_df = self._fit_rsi_conditioned_svi(self.analysis_results_df)
        self._calculate_smile_parameters(); self._calculate_market_exposure_metrics(); self._calculate_mm_delta_hedging_profile(); self._calculate_mm_vega_profile()
        logging.info(f"--- Finished Analysis for Expiry: {self.expiry_str_url} ---")
    def _get_option_by_delta(self, target_delta: float, option_type: str) -> Optional[Dict[str, Any]]:
        if self.analysis_results_df.empty or 'delta_bs' not in self.analysis_results_df.columns: return None
        relevant_options = self.analysis_results_df[(self.analysis_results_df['option_type'] == option_type.upper()) & self.analysis_results_df['delta_bs'].notna()].copy()
        if relevant_options.empty: return None
        relevant_options['delta_diff'] = abs(relevant_options['delta_bs'] - target_delta)
        try: return relevant_options.loc[relevant_options['delta_diff'].idxmin()].to_dict()
        except Exception: return None
    def _calculate_smile_parameters(self) -> None:
        df = self.analysis_results_df; defaults = {"atm_iv": None, "iv_25d_call": None, "iv_25d_put": None, "skew_rr_vol_diff": None}; self.smile_parameters = defaults.copy()
        if df.empty or self.current_spot_price is None or self.current_ttm is None: return
        atm_iv = None
        atm_calls = df[(df['option_type'] == 'C') & df['delta_bs'].notna()].copy(); atm_puts = df[(df['option_type'] == 'P') & df['delta_bs'].notna()].copy()
        if not atm_calls.empty and not atm_puts.empty:
            atm_calls['abs_delta_dist_from_0.5'] = abs(atm_calls['delta_bs'] - 0.5); atm_puts['abs_delta_dist_from_-0.5'] = abs(atm_puts['delta_bs'] - (-0.5))
            try: iv_atm_call = atm_calls.loc[atm_calls['abs_delta_dist_from_0.5'].idxmin()]['iv_api']
            except (KeyError, ValueError): iv_atm_call = None
            try: iv_atm_put = atm_puts.loc[atm_puts['abs_delta_dist_from_-0.5'].idxmin()]['iv_api']
            except (KeyError, ValueError): iv_atm_put = None
            if iv_atm_call and iv_atm_put: atm_iv = (iv_atm_call + iv_atm_put) / 2.0
        self.smile_parameters["atm_iv"] = atm_iv; call_25d = self._get_option_by_delta(0.25, 'C'); put_25d = self._get_option_by_delta(-0.25, 'P')
        iv_c25 = call_25d.get('iv_api') if call_25d else None; iv_p25 = put_25d.get('iv_api') if put_25d else None
        self.smile_parameters.update({"iv_25d_call": iv_c25, "iv_25d_put": iv_p25})
        if iv_c25 and iv_p25: self.smile_parameters["skew_rr_vol_diff"] = iv_c25 - iv_p25
    def _calculate_market_exposure_metrics(self):
        self.market_exposure_metrics = { "total_net_mm_delta_hedge_coin": None, "total_gex_usd_per_1pct_spot_move": None, "gex_profile_df": pd.DataFrame(), "total_mm_theta_pnl_net_daily_usd": 0.0, "theta_profile_df": pd.DataFrame()}
        if self.analysis_results_df.empty or self.current_spot_price is None or self.current_spot_price <= 0: return
        df = self.analysis_results_df.copy(); valid_rows_mask = (df['open_interest'].notna() & (df['open_interest'] > 0) & df['gamma_bs'].notna() & df['delta_bs'].notna() & df['theta_bs_daily_usd'].notna())
        if not valid_rows_mask.any(): return
        df.loc[valid_rows_mask, 'gex_option_usd'] = df.loc[valid_rows_mask, 'gamma_bs'] * df.loc[valid_rows_mask, 'open_interest'] * (self.current_spot_price**2) * 0.01
        df.loc[valid_rows_mask, 'mm_hedge_delta_coin'] = -1 * df.loc[valid_rows_mask, 'delta_bs'] * df.loc[valid_rows_mask, 'open_interest']
        df.loc[valid_rows_mask, 'mm_daily_theta_pnl_oi_weighted'] = -1 * df.loc[valid_rows_mask, 'theta_bs_daily_usd'] * df.loc[valid_rows_mask, 'open_interest']
        df_calc = df.dropna(subset=['gex_option_usd', 'mm_hedge_delta_coin', 'mm_daily_theta_pnl_oi_weighted'])
        if df_calc.empty: return
        self.market_exposure_metrics['total_gex_usd_per_1pct_spot_move'] = df_calc['gex_option_usd'].sum(); self.market_exposure_metrics['total_net_mm_delta_hedge_coin'] = df_calc['mm_hedge_delta_coin'].sum()
        self.market_exposure_metrics['total_mm_theta_pnl_net_daily_usd'] = df_calc['mm_daily_theta_pnl_oi_weighted'].sum()
        self.market_exposure_metrics['gex_profile_df'] = df_calc.groupby('strike')['gex_option_usd'].sum().reset_index().rename(columns={'gex_option_usd': 'gex_usd_per_1pct_spot_move'})
        theta_df = df_calc.groupby(['strike', 'option_type'])['mm_daily_theta_pnl_oi_weighted'].sum().unstack(fill_value=0).reset_index().rename(columns={'C': 'mm_theta_pnl_calls_strike', 'P': 'mm_theta_pnl_puts_strike'})
        if 'mm_theta_pnl_calls_strike' not in theta_df.columns: theta_df['mm_theta_pnl_calls_strike'] = 0
        if 'mm_theta_pnl_puts_strike' not in theta_df.columns: theta_df['mm_theta_pnl_puts_strike'] = 0
        self.market_exposure_metrics['theta_profile_df'] = theta_df
    def _calculate_mm_delta_hedging_profile(self):
        if self.analysis_results_df.empty or self.current_spot_price is None or self.current_ttm is None: return
        df = self.analysis_results_df.dropna(subset=['strike', 'option_type', 'open_interest', 'iv_api']); df = df[df['open_interest'] > 0]
        if df.empty: return
        spot_scenarios = np.linspace(self.current_spot_price * (1 - self.mm_delta_spot_range_pct), self.current_spot_price * (1 + self.mm_delta_spot_range_pct), self.mm_delta_spot_steps); profile_data = []
        for spot in spot_scenarios:
            total_delta = sum(-greeks[0] * row['open_interest'] for _, row in df.iterrows() if (greeks := self._calculate_bs_greeks(spot, row['strike'], self.current_ttm, self.risk_free_rate, row['iv_api'], row['option_type']))[0] is not None)
            profile_data.append({"spot_price_scenario": spot, "required_mm_hedge_coin": total_delta})
        if profile_data: profile_df = pd.DataFrame(profile_data); profile_df['adjustment_abs'] = profile_df['required_mm_hedge_coin'].diff().abs(); self.mm_delta_hedging_profile_df = profile_df
    def _calculate_mm_vega_profile(self):
        if self.analysis_results_df.empty: return
        df = self.analysis_results_df.dropna(subset=['strike', 'open_interest', 'vega_bs_api_iv']); df = df[df['open_interest'] > 0]
        if df.empty: return
        df['mm_option_vega_exposure'] = -1 * df['vega_bs_api_iv'] * df['open_interest']
        self.mm_vega_profile_df = df.groupby('strike')['mm_option_vega_exposure'].sum().reset_index().rename(columns={'mm_option_vega_exposure': 'total_mm_vega_coin_per_1pct_iv'})
    def get_analysis_df(self): return self.analysis_results_df.copy()
    def get_smile_parameters(self): return self.smile_parameters.copy()
    def get_market_exposure_metrics(self): return copy.deepcopy(self.market_exposure_metrics)
    def get_mm_delta_hedging_profile_df(self): return self.mm_delta_hedging_profile_df.copy()
    def get_mm_vega_profile_df(self): return self.mm_vega_profile_df.copy()

# ==============================================================================
# MAIN EXECUTION BLOCK
# ==============================================================================
if __name__ == "__main__":
    st.sidebar.title("Configuration")
    selected_coin = st.sidebar.radio(
        "Select Asset",
        ("BTC", "ETH"),
        horizontal=True,
        key='coin_select'
    )
    
    COIN = selected_coin
    TARGET_PERPETUAL = f"{COIN}-PERPETUAL"  # Deribit uses same format

    st.title(f"📈 Options Market Analysis: {COIN}")
    st.caption(f"Last Refresh: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S %Z')}")

    if not check_api_health(): st.error("API Health Check Failed. Please try again later."); st.stop()

    # Sigma filtering options
    col1, col2 = st.columns([2, 1])
    with col1:
        sigma_level = st.selectbox("Sigma Filtering", ["None", "1σ", "2σ", "3σ"], index=2, help="Filter options by standard deviations from current price")
        use_sigma_filter = sigma_level != "None"
        sigma_multiplier = 1.0 if sigma_level == "1σ" else 2.0 if sigma_level == "2σ" else 3.0 if sigma_level == "3σ" else 2.0
    with col2:
        load_all = st.button("Load All Options", help="Load all available options (may take several minutes)")
    
    # No max_instruments limit - let sigma filtering determine the number of options
    max_instruments = None
    
    with st.spinner(f"Fetching and enriching {COIN} market data..."):
        # First get the current spot price for sigma filtering
        ticker_perp = fetch_ticker(TARGET_PERPETUAL)
        current_spot_price = float(ticker_perp["mark_price"]) if ticker_perp and ticker_perp.get("mark_price") else None
        if current_spot_price is None: st.error(f"Could not determine spot price for {COIN}."); st.stop()
        
        st.info(f"Current {COIN} price: ${current_spot_price:,.2f}")
        
        # Only fetch instruments for the selected coin
        all_instruments_data_raw = fetch_instruments(COIN)
        if not all_instruments_data_raw: st.error(f"Failed to fetch {COIN} instrument list."); st.stop()
        
        # Since we already filtered by coin, we can use the data directly
        all_instruments_data = enrich_instrument_data_with_tickers(
            all_instruments_data_raw, COIN, max_instruments, current_spot_price, use_sigma_filter, sigma_multiplier
        )
        if not all_instruments_data:
            st.error(f"Could not retrieve any option data for {COIN}. The application cannot proceed.")
            st.stop()

        all_expiries = get_all_future_expiries_from_data(COIN, all_instruments_data)
        if not all_expiries: st.error(f"No future expiries found for {COIN}."); st.stop()
        
        daily_hist_df = fetch_historical_data(f"{COIN}/USD", exchange_id='deribit', days_lookback=365, timeframe='1d')
        hourly_hist_df = fetch_historical_data(f"{COIN}/USD", exchange_id='deribit', days_lookback=30, timeframe='1h')
        historical_hv = calculate_annualized_hv(daily_hist_df['mark_price_close'])
    
    daily_hist_df = add_indicators_to_df(daily_hist_df, rsi_period=14)
    if not hourly_hist_df.empty:
        hourly_hist_df = add_indicators_to_df(hourly_hist_df, rsi_period=14, rsi_col_name='rsi_14h')
        hourly_hist_df = add_indicators_to_df(hourly_hist_df, rsi_period=336, rsi_col_name='rsi_24h')
    
    latest_rsi_14h = hourly_hist_df['rsi_14h'].iloc[-1] if not hourly_hist_df.empty and 'rsi_14h' in hourly_hist_df.columns and not hourly_hist_df['rsi_14h'].isna().all() else 50.0
    latest_rsi_24h = hourly_hist_df['rsi_24h'].iloc[-1] if not hourly_hist_df.empty and 'rsi_24h' in hourly_hist_df.columns and not hourly_hist_df['rsi_24h'].isna().all() else 50.0

    st.sidebar.metric(label=f"Current {COIN} Spot Price", value=f"${current_spot_price:,.2f}")
    st.sidebar.metric(label=f"30-Day Hist. Volatility", value=f"{historical_hv:.2%}" if historical_hv else "N/A")
    st.sidebar.metric(label="RSI (14-Days)", value=f"{latest_rsi_24h:.1f}")
    st.sidebar.metric(label="RSI (14-Hour)", value=f"{latest_rsi_14h:.1f}")

    analyzers = {}
    with st.spinner(f"Analyzing all {COIN} expiries with RSI-conditioned model..."):
        for expiry_str in all_expiries:
            instrument_names = [instr['instrument_name'] for instr in all_instruments_data if instr.get('instrument_name', '').startswith(f"{COIN}-{expiry_str}-")]
            if instrument_names:
                analyzer = ExpiryVegaAnalyzer(coin=COIN, expiry_date_str=expiry_str, perpetual_instrument_name=TARGET_PERPETUAL, prefetched_spot_price=current_spot_price, global_hv=historical_hv, latest_rsi_daily=latest_rsi_24h, latest_rsi_hourly=latest_rsi_14h)
                analyzer.run_analysis(instrument_names); analyzers[expiry_str] = analyzer

    st.header("Aggregated Market Positioning (All Expiries)")
    st.info(f"""
    Based on the "Short is Long" concept from SqueezeMetrics, these charts show the **inverse** of the public's positioning.
    - **MM Delta Hedge:** When Market Makers are net short (positive hedge value), it implies the public is net long calls/short puts (Bullish). A positive value means MMs need to buy {COIN} to hedge.
    - **MM Vega Exposure:** Shows strikes where MMs (and thus the market) are most sensitive to changes in Implied Volatility.
    """)
    
    col1_agg, col2_agg = st.columns(2)
    with col1_agg:
        market_wide_delta_df = calculate_market_wide_delta_profile(analyzers)
        plot_market_wide_delta_profile(market_wide_delta_df, current_spot_price, COIN)
        
        # Add public positioning chart below MM delta profile
        public_positioning_df = calculate_public_positioning_profile(analyzers)
        plot_public_positioning_profile(public_positioning_df, current_spot_price, COIN)
        
        # Add gamma exposure chart
        if not market_wide_delta_df.empty and 'gamma_exposure' in market_wide_delta_df.columns:
            # Debug: Show gamma exposure statistics
            gamma_stats = market_wide_delta_df['gamma_exposure'].describe()
            st.markdown(f"#### Market-Wide Gamma Exposure - {COIN}")
            st.caption("*Shows acceleration effects - how hedge requirements change as price moves*")
            
            # Debug info
            with st.expander("🔍 Gamma Exposure Debug Info"):
                st.write("Gamma exposure statistics:")
                st.write(gamma_stats)
                st.write("Sample gamma values:")
                st.write(market_wide_delta_df[['spot_price_scenario', 'gamma_exposure']].head(10))
                
                # Show debug calculation info
                st.write("Debug calculation details:")
                if hasattr(calculate_market_wide_delta_profile, 'debug_info'):
                    debug_df = pd.DataFrame(calculate_market_wide_delta_profile.debug_info)
                    st.dataframe(debug_df)
            
            gamma_chart = alt.Chart(market_wide_delta_df).mark_line(
                color='purple',
                strokeWidth=3
            ).encode(
                x=alt.X('spot_price_scenario:Q', title='Spot Price Scenario ($)', axis=alt.Axis(format='$,.0f', labelAngle=0)),
                y=alt.Y('gamma_exposure:Q', title=f'MM Gamma Exposure ({COIN})', axis=alt.Axis(format=",.0f"), scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip('spot_price_scenario:Q', format='$,.0f', title='Spot Price'),
                    alt.Tooltip('gamma_exposure:Q', format=',.0f', title=f'Gamma Exposure ({COIN})')
                ]
            )
            
            spot_rule_gamma = alt.Chart(pd.DataFrame({'spot': [current_spot_price]})).mark_rule(
                color='blue', 
                strokeDash=[5, 5], 
                strokeWidth=2
            ).encode(x='spot:Q')
            
            gamma_chart_final = (gamma_chart + spot_rule_gamma).properties(
                title=f"MM Gamma Exposure Profile - {COIN}",
                height=350
            ).interactive()
            
            st.altair_chart(gamma_chart_final, use_container_width=True, theme="streamlit")
            
            # Add gamma interpretation
            if not market_wide_delta_df.empty:
                # Analyze the gamma exposure curve characteristics
                gamma_values = market_wide_delta_df['gamma_exposure']
                gamma_min = gamma_values.min()
                gamma_max = gamma_values.max()
                gamma_range = gamma_max - gamma_min
                
                # Find the closest price scenario to current spot
                market_wide_delta_df['price_diff'] = abs(market_wide_delta_df['spot_price_scenario'] - current_spot_price)
                closest_row = market_wide_delta_df.loc[market_wide_delta_df['price_diff'].idxmin()]
                current_gamma = closest_row['gamma_exposure']
                
                # Determine overall gamma profile characteristics
                if gamma_range < 1e-6:  # Essentially flat
                    profile_type = "FLAT"
                    interpretation = "Gamma exposure is constant across price scenarios - no acceleration effects"
                elif gamma_max < 0:  # All negative (acceleration)
                    profile_type = "NEGATIVE"
                    interpretation = "MMs are short gamma across all price scenarios - price moves will accelerate"
                elif gamma_min > 0:  # All positive (deceleration)
                    profile_type = "POSITIVE" 
                    interpretation = "MMs are long gamma across all price scenarios - price moves will decelerate"
                else:  # Mixed (crosses zero)
                    profile_type = "MIXED"
                    interpretation = "Gamma exposure changes sign across price scenarios - acceleration effects vary"
                
                st.info(f"**Gamma Profile**: {profile_type} | **Range**: {gamma_min:,.0f} to {gamma_max:,.0f} {COIN} | **Current**: {current_gamma:,.0f} {COIN} | **Interpretation**: {interpretation}")

    with col2_agg:
        all_mm_vega_profiles_dfs = [analyzer.get_mm_vega_profile_df() for analyzer in analyzers.values() if not analyzer.get_mm_vega_profile_df().empty]
        if all_mm_vega_profiles_dfs:
            market_wide_mm_vega_profile_concat_df = pd.concat(all_mm_vega_profiles_dfs, ignore_index=True)
            market_wide_mm_vega_aggregated_plot_df = market_wide_mm_vega_profile_concat_df.groupby('strike')['total_mm_vega_coin_per_1pct_iv'].sum().reset_index()
            
            st.markdown(f"#### Market-Wide MM Vega Exposure - {COIN}")
            vega_agg_chart = alt.Chart(market_wide_mm_vega_aggregated_plot_df).mark_bar(color='steelblue').encode(
                x=alt.X('strike:Q', title="Strike ($)", axis=alt.Axis(format='$,.0f')),
                y=alt.Y('total_mm_vega_coin_per_1pct_iv:Q', title=f"Total MM Vega ({COIN} / 1% IV)"),
                tooltip=['strike:Q', 'total_mm_vega_coin_per_1pct_iv:Q']
            ).properties(height=400, title=f"Aggregated MM Vega Profile - {COIN}").interactive()
            st.altair_chart(vega_agg_chart, use_container_width=True, theme="streamlit")
        else:
            st.info("Market-Wide Vega Profile data not available.")

    all_results_dfs = [analyzer.get_analysis_df() for analyzer in analyzers.values() if not analyzer.get_analysis_df().empty]

    st.markdown("---")
    st.header("Per-Expiry Details")
    st.info("Click on an expiry date below to expand its detailed analysis.")
    analysis_displayed_count = 0
    for expiry_str in all_expiries:
        if expiry_str in analyzers:
            analyzer = analyzers[expiry_str]
            if not analyzer.get_analysis_df().empty:
                with st.expander(f"▶️ Analysis for Expiry: {expiry_str}", expanded=(analysis_displayed_count == 0)):
                    plot_expiry_analysis(df_analysis=analyzer.get_analysis_df(), expiry_str=expiry_str, current_spot=analyzer.current_spot_price, historical_hv=historical_hv, market_exposure_data=analyzer.get_market_exposure_metrics(), mm_delta_profile_df=analyzer.get_mm_delta_hedging_profile_df(), mm_vega_profile_df=analyzer.get_mm_vega_profile_df(), coin=COIN)
                analysis_displayed_count += 1
    if analysis_displayed_count == 0: st.warning("No expiries with sufficient data were found to generate an analysis.")

    st.markdown("---")
    st.header("Global & Strategic Analysis")
    term_structure_data = []
    filtered_out_expiries = []
    
    for analyzer in analyzers.values():
        # Filter out expired options (DTE <= 0) from compass
        if (not analyzer.get_analysis_df().empty and 
            analyzer.smile_parameters and 
            analyzer.current_ttm is not None and 
            analyzer.current_ttm > 0.001):  # Exclude options with DTE <= 1 day (0.001 years ≈ 0.37 days)
            term_structure_data.append({"expiry_date": analyzer.expiry_str_url, "ttm_years": analyzer.current_ttm, "ttm_days": analyzer.current_ttm * 365.25, **analyzer.smile_parameters})
        elif analyzer.current_ttm is not None and analyzer.current_ttm <= 0.001:
            # Track filtered out expiries for debugging
            filtered_out_expiries.append(f"{analyzer.expiry_str_url} (DTE: {analyzer.current_ttm * 365.25:.1f} days)")
    
    # Show debug info about filtered expiries
    if filtered_out_expiries:
        with st.expander("🔍 Debug: Filtered Out Expiries"):
            st.write("The following expiries were excluded from the compass (DTE ≤ 1 day):")
            for expiry in filtered_out_expiries:
                st.write(f"- {expiry}")
    if term_structure_data:
        term_structure_df = pd.DataFrame(term_structure_data).sort_values("ttm_years").reset_index(drop=True)
        plot_enhanced_compass(term_structure_df)
        with st.expander("Show Volatility Term Structure Data"):
            # Debug: Show raw values first
            st.write("Raw data:")
            st.dataframe(term_structure_df)
            st.write("Formatted data:")
            # Handle NaN values to prevent RuntimeWarning in styling
            formatted_df = term_structure_df.copy()
            for col in ["atm_iv", "iv_25d_call", "iv_25d_put", "skew_rr_vol_diff"]:
                if col in formatted_df.columns:
                    formatted_df[col] = formatted_df[col].fillna(0)  # Replace NaN with 0 for formatting
            st.dataframe(formatted_df.style.format({"atm_iv": "{:.2%}", "iv_25d_call": "{:.2%}", "iv_25d_put": "{:.2%}", "skew_rr_vol_diff": "{:.2%}"}))

    st.subheader(f"💡 Strategic Insights for {COIN}")
    with st.spinner("Running final strategic analysis..."):
        macd_val, signal_val, macd_is_bullish = cc_finder_calculate_macd_pandas(daily_hist_df['mark_price_close'].to_numpy()) if not daily_hist_df.empty else (0,0,False)
        sentiment = "Bullish" if macd_is_bullish else "Bearish"
        current_atm_iv, past_ivs = get_atm_iv_and_hist_ivs(all_instruments_data, current_spot_price, datetime.now(timezone.utc), COIN)
        iv_rank = calculate_ivr(current_atm_iv, past_ivs) if current_atm_iv and past_ivs else None
        
        iv_hv_ratio = (current_atm_iv / historical_hv) if current_atm_iv and historical_hv and historical_hv > 0 else None

        st.markdown("--- Contextual Advice ---")
        advice_cols = st.columns(3)
        with advice_cols[0]: st.metric("Market Sentiment (MACD)", sentiment)
        with advice_cols[1]: st.metric("Volatility State (IV Rank)", f"{iv_rank:.1%}" if iv_rank is not None else "N/A")
        with advice_cols[2]: st.metric("IV/HV Ratio", f"{iv_hv_ratio:.2f}" if iv_hv_ratio is not None else "N/A", help=">1 suggests options are 'expensive'; <1 suggests 'cheap'.")

        is_bullish_rsi = max(latest_rsi_24h, latest_rsi_14h) > 65
        is_bearish_rsi = min(latest_rsi_24h, latest_rsi_14h) < 35
        
        advice_str = "Neutral stance advised. No strong directional or volatility signals from RSI."
        if iv_rank is not None:
            if is_bullish_rsi:
                if iv_rank > 0.6: advice_str = "📈 **Bullish & High IV:** Strong environment for selling put credit spreads or covered calls. High premium provides a good cushion."
                else: advice_str = "↗️ **Bullish & Low IV:** Favorable for buying calls or call debit spreads. Options are relatively cheap."
            elif is_bearish_rsi:
                if iv_rank > 0.6: advice_str = "📉 **Bearish & High IV:** Strong environment for selling call credit spreads. High premiums offer better risk/reward."
                else: advice_str = "↘️ **Bearish & Low IV:** Favorable for buying puts or put debit spreads."
            elif sentiment == "Neutral":
                if iv_rank > 0.7: advice_str = "💰 **Neutral & High IV:** Prime conditions for premium-selling strategies like Iron Condors or Strangles to collect high theta decay."
                elif iv_rank < 0.3: advice_str = "⏳ **Neutral & Low IV:** Difficult environment. Consider calendar spreads or waiting for volatility to increase."
        st.info(advice_str)

        st.markdown(f"**Covered Call Analysis**")
        with st.expander("Show Raw Data Used for Scoring"):
            st.code(f"""
Timestamp: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S %Z')}
Current {COIN} Spot Price: ${current_spot_price:,.2f}
RSI (24-Hour): {latest_rsi_24h:.2f}
RSI (14-Hour): {latest_rsi_14h:.2f}
MACD: {macd_val:.4f}, Signal: {signal_val:.4f}, MACD Bullish: {macd_is_bullish}
Current ATM IV (~30d): {f'{current_atm_iv:.2%}' if current_atm_iv else 'N/A'}
Historical Volatility (30d): {f'{historical_hv:.2%}' if historical_hv else 'N/A'}
IV/HV Ratio: {f'{iv_hv_ratio:.2f}' if iv_hv_ratio is not None else 'N/A'}
IV Rank (vs 30d): {f'{iv_rank:.2%}' if iv_rank is not None else 'Not calculable'}""")

        all_options_df = pd.concat(all_results_dfs, ignore_index=True) if all_results_dfs else pd.DataFrame()
        if not all_options_df.empty:
            # Filter out options with DTE <= 0 (not tradeable)
            tradeable_options = all_options_df[all_options_df['T_years'] * 365 > 0].copy()
            cc_candidates = tradeable_options[(tradeable_options['option_type'] == 'C') & (tradeable_options['strike'] > current_spot_price)].copy()
            if not cc_candidates.empty:
                cc_candidates['score'] = cc_candidates.apply(score_covered_call_candidate, axis=1, current_spot_price=current_spot_price, rsi_24_hour=latest_rsi_24h, rsi_14_hour=latest_rsi_14h)
                top_cc = cc_candidates.sort_values('score', ascending=False).head(CC_FINDER_TOP_N_OPTIONS)
                if not top_cc.empty:
                    st.markdown("**Top Covered Call Candidates**")
                    st.caption("""
                    💡 **Highlighting Guide**: 
                    - 🟢 **Bold Green Text**: Delta < 0.30 AND premium ~1% of spot price (ideal candidates)
                    - 🟢 **Green Text**: Delta < 0.30 only (safer strikes)
                    - 🔵 **Blue Text**: Premium ~1% of spot price only (good premium)
                    
                    **Scoring**: Delta < 0.30 options receive bonus points for better risk/reward.
                    """)
                    
                    prem_col_name = f'Prem({COIN})'
                    theta_col_name = 'Theta(USD)'
                    top_cc['DTE'] = top_cc['T_years'] * 365
                    top_cc[prem_col_name] = top_cc['mark_price']
                    top_cc[theta_col_name] = top_cc['theta_bs_daily_usd']
                    top_cc['P(ITM)'] = top_cc['delta_bs']
                    top_cc['AnnYield%'] = (top_cc[prem_col_name] / 1.0) * (365 / top_cc['DTE']) * 100
                    top_cc['Cushion%'] = (top_cc['strike'] - current_spot_price) / current_spot_price * 100
                    
                    display_cols = ['instrument_name', 'strike', 'DTE', prem_col_name, 'iv_api', 'delta_bs', theta_col_name, 'P(ITM)', 'AnnYield%', 'Cushion%', 'open_interest', 'score']
                    display_df = top_cc[display_cols]
                    
                    # Fix IV display by converting percentage values to decimal for formatting
                    display_df_iv_fixed = display_df.copy()
                    if 'iv_api' in display_df_iv_fixed.columns:
                        # Convert IV from percentage back to decimal for proper display
                        display_df_iv_fixed['iv_api'] = display_df_iv_fixed['iv_api'].apply(
                            lambda x: x / 100.0 if x > 1.0 else x
                        )
                    
                    format_dict = {
                        'strike': '{:,.0f}', 'DTE': '{:.1f}', prem_col_name: '{:.6f}', 
                        'iv_api': '{:.1%}', 'delta_bs': '{:.3f}', theta_col_name: '{:,.2f}', 
                        'P(ITM)': '{:.3f}', 'AnnYield%': '{:,.2f}', 'Cushion%': '{:.2f}', 
                        'open_interest': '{:.0f}', 'score': '{:,.2f}'
                    }
                    # Handle NaN values in score column to prevent RuntimeWarning in background_gradient
                    styled_df = display_df_iv_fixed.copy()
                    styled_df['score'] = styled_df['score'].fillna(0)  # Replace NaN scores with 0
                    
                    # Create styled dataframe with highlighting for low delta and 1% premium options
                    def highlight_preferred_options(row):
                        """Highlight rows with delta < 0.30 or premium ~1% of spot price"""
                        styles = [''] * len(row)
                        
                        # Check if premium is approximately 1% of spot price (0.8% to 1.2%)
                        # Premium is in ETH, spot price is in USD, so calculate percentage correctly
                        premium_eth = row[prem_col_name]
                        premium_pct = (premium_eth / 1.0) * 100  # Premium as % of 1 ETH
                        is_1pct_premium = 0.8 <= premium_pct <= 1.2
                        
                        # Check if low delta (use absolute value for puts, regular for calls)
                        is_low_delta = abs(row['delta_bs']) < 0.30
                        
                        if is_low_delta and is_1pct_premium:
                            # Both conditions: bright green text
                            return ['color: #28a745; font-weight: bold'] * len(row)
                        elif is_low_delta:
                            # Low delta only: green text
                            return ['color: #28a745'] * len(row)
                        elif is_1pct_premium:
                            # 1% premium only: blue text
                            return ['color: #007bff'] * len(row)
                        
                        return styles
                    
                    styled_table = (styled_df.style
                                  .format(format_dict)
                                  .background_gradient(subset=['score'], cmap='Greens')
                                  .apply(highlight_preferred_options, axis=1))
                    
                    st.dataframe(styled_table)
                else: st.warning("No covered call candidates met the scoring criteria.")
            else: st.warning(f"No OTM calls found to analyze for covered calls on {COIN}.")
            
            # Add Cash-Secured Put Candidates Analysis
            if not all_options_df.empty:
                # Filter out options with DTE <= 0 (not tradeable)
                tradeable_options = all_options_df[all_options_df['T_years'] * 365 > 0].copy()
                put_candidates = tradeable_options[(tradeable_options['option_type'] == 'P') & (tradeable_options['strike'] < current_spot_price)].copy()
                if not put_candidates.empty:
                    put_candidates['score'] = put_candidates.apply(score_cash_secured_put_candidate, axis=1, current_spot_price=current_spot_price, rsi_24_hour=latest_rsi_24h, rsi_14_hour=latest_rsi_14h)
                    top_puts = put_candidates.sort_values('score', ascending=False).head(CC_FINDER_TOP_N_OPTIONS)
                    if not top_puts.empty:
                        st.markdown("**Top Cash-Secured Put Candidates**")
                        st.caption("""
                        💡 **Cash-Secured Put Strategy**: Sell puts at strikes below current price to collect premium and potentially buy at lower cost.
                        
                        **Highlighting Guide**: 
                        - 🟢 **Bold Green Text**: Delta < 0.30 AND premium ~1% of spot price (ideal candidates)
                        - 🟢 **Green Text**: Delta < 0.30 only (safer strikes)
                        - 🔵 **Blue Text**: Premium ~1% of spot price only (good premium)
                        
                        **Scoring**: Delta < 0.30 options receive bonus points for better risk/reward.
                        """)
                        
                        prem_col_name_puts = f'Prem({COIN})'
                        theta_col_name_puts = 'Theta(USD)'
                        top_puts['DTE'] = top_puts['T_years'] * 365
                        top_puts[prem_col_name_puts] = top_puts['mark_price']
                        top_puts[theta_col_name_puts] = top_puts['theta_bs_daily_usd']
                        top_puts['P(ITM)'] = abs(top_puts['delta_bs'])  # Use absolute value for puts
                        top_puts['AnnYield%'] = (top_puts[prem_col_name_puts] / 1.0) * (365 / top_puts['DTE']) * 100
                        top_puts['Discount%'] = (current_spot_price - top_puts['strike']) / current_spot_price * 100  # How much below spot
                        
                        display_cols_puts = ['instrument_name', 'strike', 'DTE', prem_col_name_puts, 'iv_api', 'delta_bs', theta_col_name_puts, 'P(ITM)', 'AnnYield%', 'Discount%', 'open_interest', 'score']
                        display_df_puts = top_puts[display_cols_puts]
                        
                        # Fix IV display for puts
                        display_df_puts_iv_fixed = display_df_puts.copy()
                        if 'iv_api' in display_df_puts_iv_fixed.columns:
                            display_df_puts_iv_fixed['iv_api'] = display_df_puts_iv_fixed['iv_api'].apply(
                                lambda x: x / 100.0 if x > 1.0 else x
                            )
                        
                        format_dict_puts = {
                            'strike': '{:,.0f}', 'DTE': '{:.1f}', prem_col_name_puts: '{:.6f}', 
                            'iv_api': '{:.1%}', 'delta_bs': '{:.3f}', theta_col_name_puts: '{:,.2f}', 
                            'P(ITM)': '{:.3f}', 'AnnYield%': '{:,.2f}', 'Discount%': '{:.2f}', 
                            'open_interest': '{:.0f}', 'score': '{:,.2f}'
                        }
                        
                        # Handle NaN values and create highlighting for puts
                        styled_df_puts = display_df_puts_iv_fixed.copy()
                        styled_df_puts['score'] = styled_df_puts['score'].fillna(0)
                        
                        def highlight_preferred_puts(row):
                            """Highlight rows with delta < 0.30 or premium ~1% of spot price"""
                            styles = [''] * len(row)
                            
                            # Check if premium is approximately 1% of spot price (0.8% to 1.2%)
                            # Premium is in ETH, so calculate percentage correctly
                            premium_eth = row[prem_col_name_puts]
                            premium_pct = (premium_eth / 1.0) * 100  # Premium as % of 1 ETH
                            is_1pct_premium = 0.8 <= premium_pct <= 1.2
                            
                            # Check if low delta (use absolute value for puts)
                            is_low_delta = abs(row['delta_bs']) < 0.30
                            
                            if is_low_delta and is_1pct_premium:
                                # Both conditions: bright green text
                                return ['color: #28a745; font-weight: bold'] * len(row)
                            elif is_low_delta:
                                # Low delta only: green text
                                return ['color: #28a745'] * len(row)
                            elif is_1pct_premium:
                                # 1% premium only: blue text
                                return ['color: #007bff'] * len(row)
                            
                            return styles
                        
                        styled_table_puts = (styled_df_puts.style
                                           .format(format_dict_puts)
                                           .background_gradient(subset=['score'], cmap='Greens')
                                           .apply(highlight_preferred_puts, axis=1))
                        
                        st.dataframe(styled_table_puts)
                    else: st.warning("No cash-secured put candidates met the scoring criteria.")
                else: st.warning(f"No OTM puts found to analyze for cash-secured puts on {COIN}.")

    logging.info("--- Script Finished ---")
