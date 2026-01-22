<<<<<<< HEAD
"""
深度神经网络股价预测模块
使用 LSTM 和 Prophet 模型预测
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging

# 深度学习库
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import train_test_split
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logging.warning("TensorFlow not installed. Install with: pip install tensorflow scikit-learn")

# Prophet 时间序列预测
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logging.warning("Prophet not installed. Install with: pip install prophet")

from analysis.technical_analysis import TechnicalAnalyzer

logger = logging.getLogger(__name__)


class StockPredictor:
    """股价预测器 - 使用 LSTM 和 Prophet 模型"""
    
    def __init__(self, lookback_period: int = 60, forecast_days: int = 30):
        """
        初始化预测器
        
        Args:
            lookback_period: 回望期（用于训练的历史数据天数）
            forecast_days: 预测天数
        """
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for prediction. Install with: pip install tensorflow")
        
        self.lookback_period = lookback_period
        self.forecast_days = forecast_days
        self.lstm_model = None
        self.prophet_model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.technical_analyzer = TechnicalAnalyzer()
        
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        准备特征数据（技术指标）
        
        Args:
            df: 包含 OHLCV 数据的 DataFrame
            
        Returns:
            包含技术指标的 DataFrame
        """
        # 使用技术分析器计算所有指标
        df_analyzed = self.technical_analyzer.analyze(df)
        
        # 选择关键指标作为特征
        features = pd.DataFrame(index=df.index)
        features['close'] = df['close']
        features['volume'] = df['volume']
        
        # 趋势指标
        features['sma_20'] = df_analyzed.get('MA20', df['close'])
        features['sma_50'] = df_analyzed.get('MA50', df['close'])
        features['ema_12'] = df_analyzed.get('EMA12', df['close'])
        features['ema_26'] = df_analyzed.get('EMA26', df['close'])
        
        # 动量指标
        features['rsi'] = df_analyzed.get('RSI', 50)
        features['macd'] = df_analyzed.get('MACD', 0)
        features['macd_signal'] = df_analyzed.get('MACD_Signal', 0)
        
        # 波动率指标
        features['bb_upper'] = df_analyzed.get('BB_Upper', df['close'])
        features['bb_lower'] = df_analyzed.get('BB_Lower', df['close'])
        features['atr'] = df_analyzed.get('ATR', 0)
        
        # 成交量指标
        features['obv'] = df_analyzed.get('OBV', 0)
        features['mfi'] = df_analyzed.get('MFI', 50)
        
        # 填充缺失值
        features = features.fillna(method='bfill').fillna(method='ffill')
        
        return features
    
    def create_sequences(self, data: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建时间序列数据
        
        Args:
            data: 特征数据
            target: 目标数据（收盘价）
            
        Returns:
            X, y: 训练数据和目标数据
        """
        X, y = [], []
        for i in range(self.lookback_period, len(data)):
            X.append(data[i - self.lookback_period:i])
            y.append(target[i])
        
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        构建 LSTM 模型
        
        Args:
            input_shape: 输入形状 (timesteps, features)
            
        Returns:
            编译后的模型
        """
        model = keras.Sequential([
            # 第一层 LSTM
            layers.LSTM(128, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.2),
            
            # 第二层 LSTM
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            
            # 第三层 LSTM
            layers.LSTM(32, return_sequences=False),
            layers.Dropout(0.2),
            
            # 全连接层
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            
            # 输出层
            layers.Dense(1)
        ])
        
        # 编译模型
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train(self, df: pd.DataFrame, epochs: int = 50, batch_size: int = 32, 
              validation_split: float = 0.2) -> Dict:
        """
        训练 LSTM 和 Prophet 模型
        
        Args:
            df: 历史数据 DataFrame
            epochs: LSTM训练轮数
            batch_size: 批次大小
            validation_split: 验证集比例
            
        Returns:
            训练历史和评估指标
        """
        results = {}
        
        # ===== 训练 LSTM 模型 =====
        logger.info(f"开始训练 LSTM 模型，数据量: {len(df)}")
        
        # 准备特征
        features_df = self.prepare_features(df)
        
        # 归一化特征
        features_scaled = self.feature_scaler.fit_transform(features_df.values)
        
        # 归一化目标（收盘价）
        target = df['close'].values.reshape(-1, 1)
        target_scaled = self.scaler.fit_transform(target)
        
        # 创建序列
        X_lstm, y_lstm = self.create_sequences(features_scaled, target_scaled)
        
        logger.info(f"LSTM 序列形状 - X: {X_lstm.shape}, y: {y_lstm.shape}")
        
        # 分割训练集和测试集
        split_idx = int(len(X_lstm) * (1 - validation_split))
        X_train_lstm, X_val_lstm = X_lstm[:split_idx], X_lstm[split_idx:]
        y_train_lstm, y_val_lstm = y_lstm[:split_idx], y_lstm[split_idx:]
        
        # 构建 LSTM 模型
        self.lstm_model = self.build_model(input_shape=(X_lstm.shape[1], X_lstm.shape[2]))
        
        # 早停回调
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # 训练 LSTM
        lstm_history = self.lstm_model.fit(
            X_train_lstm, y_train_lstm,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val_lstm, y_val_lstm),
            callbacks=[early_stopping],
            verbose=0
        )
        
        # 评估 LSTM
        lstm_train_loss, lstm_train_mae = self.lstm_model.evaluate(X_train_lstm, y_train_lstm, verbose=0)
        lstm_val_loss, lstm_val_mae = self.lstm_model.evaluate(X_val_lstm, y_val_lstm, verbose=0)
        
        logger.info(f"LSTM 训练完成 - Train Loss: {lstm_train_loss:.4f}, Val Loss: {lstm_val_loss:.4f}")
        
        results['lstm'] = {
            'history': lstm_history.history,
            'train_loss': lstm_train_loss,
            'train_mae': lstm_train_mae,
            'val_loss': lstm_val_loss,
            'val_mae': lstm_val_mae
        }
        
        # ===== 训练 Prophet 模型 =====
        if PROPHET_AVAILABLE:
            logger.info(f"开始训练 Prophet 模型")
            
            try:
                # Prophet 需要特定的数据格式: 'ds' (日期) 和 'y' (值)
                # 注意: Prophet 不支持带时区的日期，需要移除时区信息
                dates = pd.to_datetime(df.index)
                if dates.tz is not None:
                    dates = dates.tz_localize(None)  # 移除时区信息
                
                prophet_df = pd.DataFrame({
                    'ds': dates,
                    'y': df['close'].values
                })
                
                # 创建并训练 Prophet 模型
                # 使用保守的参数设置，适合股票价格预测
                self.prophet_model = Prophet(
                    changepoint_prior_scale=0.05,  # 保持默认的趋势灵活性
                    seasonality_prior_scale=10.0,  # 季节性影响
                    interval_width=0.95,  # 95% 置信区间
                    daily_seasonality=False,  # 股票没有每日季节性
                    weekly_seasonality=True,
                    yearly_seasonality=True
                )
                
                # 训练模型（静默模式）
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.prophet_model.fit(prophet_df)
                
                # 计算训练集误差
                in_sample_forecast = self.prophet_model.predict(prophet_df)
                prophet_train_mae = np.mean(np.abs(prophet_df['y'].values - in_sample_forecast['yhat'].values))
                
                logger.info(f"Prophet 训练完成 - Train MAE: {prophet_train_mae:.4f}")
                
                results['prophet'] = {
                    'train_mae': prophet_train_mae,
                    'available': True
                }
            except Exception as e:
                import traceback
                error_msg = f"{str(e)}\n{traceback.format_exc()}"
                logger.error(f"Prophet 训练失败: {error_msg}")
                results['prophet'] = {
                    'available': False,
                    'error': str(e),
                    'error_detail': error_msg
                }
        else:
            logger.warning("Prophet 未安装，跳过 Prophet 训练")
            results['prophet'] = {
                'available': False,
                'error': 'Prophet not installed'
            }
        
        return results
    
    def predict(self, df: pd.DataFrame) -> Dict:
        """
        使用 LSTM 和 Prophet 模型预测
        
        Args:
            df: 历史数据 DataFrame
            
        Returns:
            预测结果字典
        """
        if self.lstm_model is None:
            raise ValueError("模型未训练，请先调用 train() 方法")
        
        logger.info(f"开始预测未来 {self.forecast_days} 天股价")
        
        # ==================== LSTM 预测 ====================
        # 准备特征
        features_df = self.prepare_features(df)
        features_scaled = self.feature_scaler.transform(features_df.values)
        
        # 获取最后的序列
        last_sequence = features_scaled[-self.lookback_period:]
        
        # LSTM 预测
        lstm_predictions = []
        lstm_uncertainties = []  # 用于计算置信区间
        current_sequence = last_sequence.copy()
        
        # 计算历史预测的标准差作为不确定性估计
        historical_volatility = df['close'].pct_change().std() * df['close'].iloc[-1]
        
        for day in range(self.forecast_days):
            # 预测下一个值
            pred_scaled = self.lstm_model.predict(
                current_sequence.reshape(1, self.lookback_period, -1),
                verbose=0
            )
            
            # 反归一化
            pred_price = self.scaler.inverse_transform(pred_scaled)[0, 0]
            lstm_predictions.append(pred_price)
            
            # 计算不确定性（随着预测时间增加而增大）
            uncertainty = historical_volatility * (1 + 0.1 * day)
            lstm_uncertainties.append(uncertainty)
            
            # 更新序列
            new_features = current_sequence[-1].copy()
            new_features[0] = pred_scaled[0, 0]
            current_sequence = np.vstack([current_sequence[1:], new_features])
        
        lstm_predictions = np.array(lstm_predictions)
        lstm_uncertainties = np.array(lstm_uncertainties)
        
        # ==================== Prophet 预测 ====================
        prophet_predictions = None
        prophet_lower = None
        prophet_upper = None
        
        if PROPHET_AVAILABLE and self.prophet_model is not None:
            try:
                logger.info(f"开始 Prophet 预测")
                
                # 创建未来日期数据框
                last_date = pd.to_datetime(df.index[-1])
                if last_date.tz is not None:
                    last_date = last_date.tz_localize(None)  # 移除时区信息
                
                future_dates = pd.date_range(
                    start=last_date + timedelta(days=1),
                    periods=self.forecast_days,
                    freq='D'
                )
                
                # 确保未来日期也没有时区信息
                if future_dates.tz is not None:
                    future_dates = future_dates.tz_localize(None)
                
                future_df = pd.DataFrame({'ds': future_dates})
                
                # Prophet 预测
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    prophet_forecast = self.prophet_model.predict(future_df)
                
                prophet_predictions = prophet_forecast['yhat'].values
                prophet_lower = prophet_forecast['yhat_lower'].values
                prophet_upper = prophet_forecast['yhat_upper'].values
                
                logger.info(f"Prophet 预测完成")
                
            except Exception as e:
                logger.error(f"Prophet 预测失败: {str(e)}")
        
        # ==================== 构建结果 ====================
        # 生成预测日期
        last_date = df.index[-1]
        pred_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=self.forecast_days,
            freq='D'
        )
        
        # 构建预测 DataFrame
        predictions_df = pd.DataFrame({
            'date': pred_dates,
            'lstm_prediction': lstm_predictions,
            'lstm_upper': lstm_predictions + 1.96 * lstm_uncertainties,
            'lstm_lower': lstm_predictions - 1.96 * lstm_uncertainties,
        })
        
        # 如果有 Prophet 预测，添加到 DataFrame
        if prophet_predictions is not None:
            predictions_df['prophet_prediction'] = prophet_predictions
            predictions_df['prophet_upper'] = prophet_upper
            predictions_df['prophet_lower'] = prophet_lower
        
        # 计算趋势
        last_price = df['close'].iloc[-1]
        lstm_price_change = lstm_predictions[-1] - last_price
        lstm_price_change_pct = (lstm_price_change / last_price) * 100
        
        lstm_trend = 'bullish' if lstm_price_change > 0 else 'bearish' if lstm_price_change < 0 else 'neutral'
        
        result = {
            'predictions': predictions_df,
            'last_price': last_price,
            'lstm': {
                'prediction_values': lstm_predictions,
                'predicted_price': lstm_predictions[-1],
                'price_change': lstm_price_change,
                'price_change_pct': lstm_price_change_pct,
                'trend': lstm_trend
            }
        }
        
        # 如果有 Prophet 预测，添加相关信息
        if prophet_predictions is not None:
            prophet_price_change = prophet_predictions[-1] - last_price
            prophet_price_change_pct = (prophet_price_change / last_price) * 100
            prophet_trend = 'bullish' if prophet_price_change > 0 else 'bearish' if prophet_price_change < 0 else 'neutral'
            
            result['prophet'] = {
                'prediction_values': prophet_predictions,
                'predicted_price': prophet_predictions[-1],
                'price_change': prophet_price_change,
                'price_change_pct': prophet_price_change_pct,
                'trend': prophet_trend
            }
        
        logger.info(f"预测完成 - LSTM趋势: {lstm_trend}, 价格变化: {lstm_price_change_pct:.2f}%")
        
        return result
    
    def predict_and_evaluate(self, df: pd.DataFrame, epochs: int = 50, 
                           validation_split: float = 0.2) -> Dict:
        """
        训练模型并预测
        
        Args:
            df: 历史数据 DataFrame
            epochs: LSTM 训练轮数
            validation_split: 验证集比例
            
        Returns:
            包含训练结果和预测结果的字典
        """
        # 训练模型
        training_results = self.train(df, epochs=epochs, validation_split=validation_split)
        
        # 预测
        prediction_results = self.predict(df)
        
        result = {
            'training': training_results,
            'prediction': prediction_results
        }
        
        # 添加 LSTM 指标
        if 'lstm' in training_results:
            result['lstm_metrics'] = {
                'train_loss': training_results['lstm']['train_loss'],
                'val_loss': training_results['lstm']['val_loss'],
                'train_mae': training_results['lstm']['train_mae'],
                'val_mae': training_results['lstm']['val_mae']
            }
        
        # 添加 Prophet 指标（如果可用）
        if 'prophet' in training_results and training_results['prophet'].get('available'):
            result['prophet_metrics'] = {
                'train_mae': training_results['prophet']['train_mae']
            }
        
        return result


def test_predictor():
    """测试预测器"""
    import yfinance as yf
    
    # 下载测试数据
    print("下载测试数据...")
    ticker = yf.Ticker("AAPL")
    df = ticker.history(period="2y")
    df.columns = [col.lower() for col in df.columns]
    
    # 创建预测器
    predictor = StockPredictor(lookback_period=60, forecast_days=30)
    
    # 训练并预测
    print("训练模型并预测...")
    results = predictor.predict_and_evaluate(df)
    
    print(f"\n训练结果:")
    print(f"  训练损失: {results['training']['train_loss']:.4f}")
    print(f"  验证损失: {results['training']['val_loss']:.4f}")
    
    print(f"\n预测结果:")
    print(f"  当前价格: ${results['prediction']['last_price']:.2f}")
    print(f"  预测价格 (30天后): ${results['prediction']['predictions'][-1]:.2f}")
    print(f"  预测涨跌幅: {results['prediction']['predicted_change']:.2f}%")


if __name__ == "__main__":
    test_predictor()
=======
"""
深度神经网络股价预测模块
使用 LSTM 和 Prophet 模型预测
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging

# 深度学习库
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import train_test_split
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logging.warning("TensorFlow not installed. Install with: pip install tensorflow scikit-learn")

# Prophet 时间序列预测
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logging.warning("Prophet not installed. Install with: pip install prophet")

from analysis.technical_analysis import TechnicalAnalyzer

logger = logging.getLogger(__name__)


class StockPredictor:
    """股价预测器 - 使用 LSTM 和 Prophet 模型"""
    
    def __init__(self, lookback_period: int = 60, forecast_days: int = 30):
        """
        初始化预测器
        
        Args:
            lookback_period: 回望期（用于训练的历史数据天数）
            forecast_days: 预测天数
        """
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for prediction. Install with: pip install tensorflow")
        
        self.lookback_period = lookback_period
        self.forecast_days = forecast_days
        self.lstm_model = None
        self.prophet_model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.technical_analyzer = TechnicalAnalyzer()
        
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        准备特征数据（技术指标）
        
        Args:
            df: 包含 OHLCV 数据的 DataFrame
            
        Returns:
            包含技术指标的 DataFrame
        """
        # 使用技术分析器计算所有指标
        df_analyzed = self.technical_analyzer.analyze(df)
        
        # 选择关键指标作为特征
        features = pd.DataFrame(index=df.index)
        features['close'] = df['close']
        features['volume'] = df['volume']
        
        # 趋势指标
        features['sma_20'] = df_analyzed.get('MA20', df['close'])
        features['sma_50'] = df_analyzed.get('MA50', df['close'])
        features['ema_12'] = df_analyzed.get('EMA12', df['close'])
        features['ema_26'] = df_analyzed.get('EMA26', df['close'])
        
        # 动量指标
        features['rsi'] = df_analyzed.get('RSI', 50)
        features['macd'] = df_analyzed.get('MACD', 0)
        features['macd_signal'] = df_analyzed.get('MACD_Signal', 0)
        
        # 波动率指标
        features['bb_upper'] = df_analyzed.get('BB_Upper', df['close'])
        features['bb_lower'] = df_analyzed.get('BB_Lower', df['close'])
        features['atr'] = df_analyzed.get('ATR', 0)
        
        # 成交量指标
        features['obv'] = df_analyzed.get('OBV', 0)
        features['mfi'] = df_analyzed.get('MFI', 50)
        
        # 填充缺失值
        features = features.fillna(method='bfill').fillna(method='ffill')
        
        return features
    
    def create_sequences(self, data: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建时间序列数据
        
        Args:
            data: 特征数据
            target: 目标数据（收盘价）
            
        Returns:
            X, y: 训练数据和目标数据
        """
        X, y = [], []
        for i in range(self.lookback_period, len(data)):
            X.append(data[i - self.lookback_period:i])
            y.append(target[i])
        
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        构建 LSTM 模型
        
        Args:
            input_shape: 输入形状 (timesteps, features)
            
        Returns:
            编译后的模型
        """
        model = keras.Sequential([
            # 第一层 LSTM
            layers.LSTM(128, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.2),
            
            # 第二层 LSTM
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            
            # 第三层 LSTM
            layers.LSTM(32, return_sequences=False),
            layers.Dropout(0.2),
            
            # 全连接层
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            
            # 输出层
            layers.Dense(1)
        ])
        
        # 编译模型
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train(self, df: pd.DataFrame, epochs: int = 50, batch_size: int = 32, 
              validation_split: float = 0.2) -> Dict:
        """
        训练 LSTM 和 Prophet 模型
        
        Args:
            df: 历史数据 DataFrame
            epochs: LSTM训练轮数
            batch_size: 批次大小
            validation_split: 验证集比例
            
        Returns:
            训练历史和评估指标
        """
        results = {}
        
        # ===== 训练 LSTM 模型 =====
        logger.info(f"开始训练 LSTM 模型，数据量: {len(df)}")
        
        # 准备特征
        features_df = self.prepare_features(df)
        
        # 归一化特征
        features_scaled = self.feature_scaler.fit_transform(features_df.values)
        
        # 归一化目标（收盘价）
        target = df['close'].values.reshape(-1, 1)
        target_scaled = self.scaler.fit_transform(target)
        
        # 创建序列
        X_lstm, y_lstm = self.create_sequences(features_scaled, target_scaled)
        
        logger.info(f"LSTM 序列形状 - X: {X_lstm.shape}, y: {y_lstm.shape}")
        
        # 分割训练集和测试集
        split_idx = int(len(X_lstm) * (1 - validation_split))
        X_train_lstm, X_val_lstm = X_lstm[:split_idx], X_lstm[split_idx:]
        y_train_lstm, y_val_lstm = y_lstm[:split_idx], y_lstm[split_idx:]
        
        # 构建 LSTM 模型
        self.lstm_model = self.build_model(input_shape=(X_lstm.shape[1], X_lstm.shape[2]))
        
        # 早停回调
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # 训练 LSTM
        lstm_history = self.lstm_model.fit(
            X_train_lstm, y_train_lstm,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val_lstm, y_val_lstm),
            callbacks=[early_stopping],
            verbose=0
        )
        
        # 评估 LSTM
        lstm_train_loss, lstm_train_mae = self.lstm_model.evaluate(X_train_lstm, y_train_lstm, verbose=0)
        lstm_val_loss, lstm_val_mae = self.lstm_model.evaluate(X_val_lstm, y_val_lstm, verbose=0)
        
        logger.info(f"LSTM 训练完成 - Train Loss: {lstm_train_loss:.4f}, Val Loss: {lstm_val_loss:.4f}")
        
        results['lstm'] = {
            'history': lstm_history.history,
            'train_loss': lstm_train_loss,
            'train_mae': lstm_train_mae,
            'val_loss': lstm_val_loss,
            'val_mae': lstm_val_mae
        }
        
        # ===== 训练 Prophet 模型 =====
        if PROPHET_AVAILABLE:
            logger.info(f"开始训练 Prophet 模型")
            
            try:
                # Prophet 需要特定的数据格式: 'ds' (日期) 和 'y' (值)
                # 注意: Prophet 不支持带时区的日期，需要移除时区信息
                dates = pd.to_datetime(df.index)
                if dates.tz is not None:
                    dates = dates.tz_localize(None)  # 移除时区信息
                
                prophet_df = pd.DataFrame({
                    'ds': dates,
                    'y': df['close'].values
                })
                
                # 创建并训练 Prophet 模型
                # 使用保守的参数设置，适合股票价格预测
                self.prophet_model = Prophet(
                    changepoint_prior_scale=0.05,  # 保持默认的趋势灵活性
                    seasonality_prior_scale=10.0,  # 季节性影响
                    interval_width=0.95,  # 95% 置信区间
                    daily_seasonality=False,  # 股票没有每日季节性
                    weekly_seasonality=True,
                    yearly_seasonality=True
                )
                
                # 训练模型（静默模式）
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.prophet_model.fit(prophet_df)
                
                # 计算训练集误差
                in_sample_forecast = self.prophet_model.predict(prophet_df)
                prophet_train_mae = np.mean(np.abs(prophet_df['y'].values - in_sample_forecast['yhat'].values))
                
                logger.info(f"Prophet 训练完成 - Train MAE: {prophet_train_mae:.4f}")
                
                results['prophet'] = {
                    'train_mae': prophet_train_mae,
                    'available': True
                }
            except Exception as e:
                import traceback
                error_msg = f"{str(e)}\n{traceback.format_exc()}"
                logger.error(f"Prophet 训练失败: {error_msg}")
                results['prophet'] = {
                    'available': False,
                    'error': str(e),
                    'error_detail': error_msg
                }
        else:
            logger.warning("Prophet 未安装，跳过 Prophet 训练")
            results['prophet'] = {
                'available': False,
                'error': 'Prophet not installed'
            }
        
        return results
    
    def predict(self, df: pd.DataFrame) -> Dict:
        """
        使用 LSTM 和 Prophet 模型预测
        
        Args:
            df: 历史数据 DataFrame
            
        Returns:
            预测结果字典
        """
        if self.lstm_model is None:
            raise ValueError("模型未训练，请先调用 train() 方法")
        
        logger.info(f"开始预测未来 {self.forecast_days} 天股价")
        
        # ==================== LSTM 预测 ====================
        # 准备特征
        features_df = self.prepare_features(df)
        features_scaled = self.feature_scaler.transform(features_df.values)
        
        # 获取最后的序列
        last_sequence = features_scaled[-self.lookback_period:]
        
        # LSTM 预测
        lstm_predictions = []
        lstm_uncertainties = []  # 用于计算置信区间
        current_sequence = last_sequence.copy()
        
        # 计算历史预测的标准差作为不确定性估计
        historical_volatility = df['close'].pct_change().std() * df['close'].iloc[-1]
        
        for day in range(self.forecast_days):
            # 预测下一个值
            pred_scaled = self.lstm_model.predict(
                current_sequence.reshape(1, self.lookback_period, -1),
                verbose=0
            )
            
            # 反归一化
            pred_price = self.scaler.inverse_transform(pred_scaled)[0, 0]
            lstm_predictions.append(pred_price)
            
            # 计算不确定性（随着预测时间增加而增大）
            uncertainty = historical_volatility * (1 + 0.1 * day)
            lstm_uncertainties.append(uncertainty)
            
            # 更新序列
            new_features = current_sequence[-1].copy()
            new_features[0] = pred_scaled[0, 0]
            current_sequence = np.vstack([current_sequence[1:], new_features])
        
        lstm_predictions = np.array(lstm_predictions)
        lstm_uncertainties = np.array(lstm_uncertainties)
        
        # ==================== Prophet 预测 ====================
        prophet_predictions = None
        prophet_lower = None
        prophet_upper = None
        
        if PROPHET_AVAILABLE and self.prophet_model is not None:
            try:
                logger.info(f"开始 Prophet 预测")
                
                # 创建未来日期数据框
                last_date = pd.to_datetime(df.index[-1])
                if last_date.tz is not None:
                    last_date = last_date.tz_localize(None)  # 移除时区信息
                
                future_dates = pd.date_range(
                    start=last_date + timedelta(days=1),
                    periods=self.forecast_days,
                    freq='D'
                )
                
                # 确保未来日期也没有时区信息
                if future_dates.tz is not None:
                    future_dates = future_dates.tz_localize(None)
                
                future_df = pd.DataFrame({'ds': future_dates})
                
                # Prophet 预测
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    prophet_forecast = self.prophet_model.predict(future_df)
                
                prophet_predictions = prophet_forecast['yhat'].values
                prophet_lower = prophet_forecast['yhat_lower'].values
                prophet_upper = prophet_forecast['yhat_upper'].values
                
                logger.info(f"Prophet 预测完成")
                
            except Exception as e:
                logger.error(f"Prophet 预测失败: {str(e)}")
        
        # ==================== 构建结果 ====================
        # 生成预测日期
        last_date = df.index[-1]
        pred_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=self.forecast_days,
            freq='D'
        )
        
        # 构建预测 DataFrame
        predictions_df = pd.DataFrame({
            'date': pred_dates,
            'lstm_prediction': lstm_predictions,
            'lstm_upper': lstm_predictions + 1.96 * lstm_uncertainties,
            'lstm_lower': lstm_predictions - 1.96 * lstm_uncertainties,
        })
        
        # 如果有 Prophet 预测，添加到 DataFrame
        if prophet_predictions is not None:
            predictions_df['prophet_prediction'] = prophet_predictions
            predictions_df['prophet_upper'] = prophet_upper
            predictions_df['prophet_lower'] = prophet_lower
        
        # 计算趋势
        last_price = df['close'].iloc[-1]
        lstm_price_change = lstm_predictions[-1] - last_price
        lstm_price_change_pct = (lstm_price_change / last_price) * 100
        
        lstm_trend = 'bullish' if lstm_price_change > 0 else 'bearish' if lstm_price_change < 0 else 'neutral'
        
        result = {
            'predictions': predictions_df,
            'last_price': last_price,
            'lstm': {
                'prediction_values': lstm_predictions,
                'predicted_price': lstm_predictions[-1],
                'price_change': lstm_price_change,
                'price_change_pct': lstm_price_change_pct,
                'trend': lstm_trend
            }
        }
        
        # 如果有 Prophet 预测，添加相关信息
        if prophet_predictions is not None:
            prophet_price_change = prophet_predictions[-1] - last_price
            prophet_price_change_pct = (prophet_price_change / last_price) * 100
            prophet_trend = 'bullish' if prophet_price_change > 0 else 'bearish' if prophet_price_change < 0 else 'neutral'
            
            result['prophet'] = {
                'prediction_values': prophet_predictions,
                'predicted_price': prophet_predictions[-1],
                'price_change': prophet_price_change,
                'price_change_pct': prophet_price_change_pct,
                'trend': prophet_trend
            }
        
        logger.info(f"预测完成 - LSTM趋势: {lstm_trend}, 价格变化: {lstm_price_change_pct:.2f}%")
        
        return result
    
    def predict_and_evaluate(self, df: pd.DataFrame, epochs: int = 50, 
                           validation_split: float = 0.2) -> Dict:
        """
        训练模型并预测
        
        Args:
            df: 历史数据 DataFrame
            epochs: LSTM 训练轮数
            validation_split: 验证集比例
            
        Returns:
            包含训练结果和预测结果的字典
        """
        # 训练模型
        training_results = self.train(df, epochs=epochs, validation_split=validation_split)
        
        # 预测
        prediction_results = self.predict(df)
        
        result = {
            'training': training_results,
            'prediction': prediction_results
        }
        
        # 添加 LSTM 指标
        if 'lstm' in training_results:
            result['lstm_metrics'] = {
                'train_loss': training_results['lstm']['train_loss'],
                'val_loss': training_results['lstm']['val_loss'],
                'train_mae': training_results['lstm']['train_mae'],
                'val_mae': training_results['lstm']['val_mae']
            }
        
        # 添加 Prophet 指标（如果可用）
        if 'prophet' in training_results and training_results['prophet'].get('available'):
            result['prophet_metrics'] = {
                'train_mae': training_results['prophet']['train_mae']
            }
        
        return result


def test_predictor():
    """测试预测器"""
    import yfinance as yf
    
    # 下载测试数据
    print("下载测试数据...")
    ticker = yf.Ticker("AAPL")
    df = ticker.history(period="2y")
    df.columns = [col.lower() for col in df.columns]
    
    # 创建预测器
    predictor = StockPredictor(lookback_period=60, forecast_days=30)
    
    # 训练并预测
    print("训练模型并预测...")
    results = predictor.predict_and_evaluate(df)
    
    print(f"\n训练结果:")
    print(f"  训练损失: {results['training']['train_loss']:.4f}")
    print(f"  验证损失: {results['training']['val_loss']:.4f}")
    
    print(f"\n预测结果:")
    print(f"  当前价格: ${results['prediction']['last_price']:.2f}")
    print(f"  预测价格 (30天后): ${results['prediction']['predictions'][-1]:.2f}")
    print(f"  预测涨跌幅: {results['prediction']['predicted_change']:.2f}%")


if __name__ == "__main__":
    test_predictor()
>>>>>>> 659f995a6a7ca7747253e5e63df7394b512c9dc4
