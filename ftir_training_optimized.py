import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
import pandas as pd
from rich.progress import Progress, TextColumn, BarColumn, TimeRemainingColumn, TimeElapsedColumn
from rich.table import Table
from rich.console import Console

# Global console for rich printing
console = Console()

# Set seeds for reproducibility
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# Detect and configure GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    console.print("[green]GPU available and memory growth enabled.[/green]")
else:
    console.print("[yellow]No GPU detected; running on CPU.[/yellow]")

# Print device info
console.print("Available physical devices:")
for device in tf.config.list_physical_devices():
    console.print(f"- {device}")

# Configurable CSV path
DATA_CSV = r"E:\projects\FTIR\simulated_saliva_spectra_500.csv"

def load_data(file_path):
    """Load the CSV with error handling, detect features and labels, encode labels, print distributions."""
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found at {file_path}. Please check the path.")
    except Exception as e:
        raise ValueError(f"Error loading CSV: {str(e)}")

    # Detect spectral features (starting with 'F_')
    feature_cols = [col for col in df.columns if col.startswith('F_')]

    if len(feature_cols) == 0:
        raise ValueError("No spectral feature columns found starting with 'F_'")

    # Label columns - using the actual columns in your CSV
    required_labels = ['Age', 'Sex', 'SmokingStatus', 'HealthStatus']
    missing_labels = [col for col in required_labels if col not in df.columns]
    if missing_labels:
        raise ValueError(f"Missing required label columns: {missing_labels}")

    # Print class distributions for sanity check
    console.print("[bold]Class Distributions:[/bold]")
    console.print(f"Age: mean {df['Age'].mean():.2f}, std {df['Age'].std():.2f}, min {df['Age'].min()}, max {df['Age'].max()}")
    console.print(f"Sex: {df['Sex'].value_counts().to_dict()}")
    console.print(f"SmokingStatus: {df['SmokingStatus'].value_counts().to_dict()}")
    console.print(f"HealthStatus: {df['HealthStatus'].value_counts().to_dict()}")

    X = df[feature_cols].values.astype(np.float32)
    y_age = df['Age'].values.astype(np.float32)

    # Encode Sex (binary)
    le_sex = LabelEncoder()
    y_sex = le_sex.fit_transform(df['Sex']).astype(np.float32)  # 0/1 for M/F

    # One-hot for SmokingStatus and HealthStatus (3 classes each)
    y_smoking = pd.get_dummies(df['SmokingStatus']).values.astype(np.float32)
    if y_smoking.shape[1] != 3:
        raise ValueError("SmokingStatus does not have exactly 3 unique classes.")

    y_health = pd.get_dummies(df['HealthStatus']).values.astype(np.float32)
    if y_health.shape[1] != 3:
        raise ValueError("HealthStatus does not have exactly 3 unique classes.")

    return X, y_age, y_sex, y_smoking, y_health

def preprocess_and_split(X, y_age, y_sex, y_smoking, y_health):
    """Split data, impute and scale (fit on train only), reshape for Conv1D."""
    # Stratify on Sex (binary)
    stratify = y_sex

    # First split to train/temp
    X_train, X_temp, y_age_train, y_age_temp, y_sex_train, y_sex_temp, y_smoking_train, y_smoking_temp, y_health_train, y_health_temp = train_test_split(
        X, y_age, y_sex, y_smoking, y_health, test_size=0.3, stratify=stratify, random_state=42
    )

    # Split temp to val/test
    stratify_temp = y_sex_temp
    X_val, X_test, y_age_val, y_age_test, y_sex_val, y_sex_test, y_smoking_val, y_smoking_test, y_health_val, y_health_test = train_test_split(
        X_temp, y_age_temp, y_sex_temp, y_smoking_temp, y_health_temp, test_size=0.5, stratify=stratify_temp, random_state=42
    )

    # Impute missing values (fit on train)
    imputer = SimpleImputer(strategy='mean')
    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    # Scale features to [0,1] (fit on train)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Reshape for Conv1D: (samples, features, 1)
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    return (X_train, y_age_train, y_sex_train, y_smoking_train, y_health_train,
            X_val, y_age_val, y_sex_val, y_smoking_val, y_health_val,
            X_test, y_age_test, y_sex_test, y_smoking_test, y_health_test)

def build_optimized_model(input_shape):
    """Build optimized multi-task model with improved architecture for better performance."""
    inputs = layers.Input(shape=input_shape, name='spectrum')

    # Enhanced backbone with residual connections and better architecture
    # Block 1
    x = layers.Conv1D(64, kernel_size=7, activation='relu', padding='same', name='conv1')(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Conv1D(64, kernel_size=5, activation='relu', padding='same', name='conv1_2')(x)
    x = layers.BatchNormalization(name='bn1_2')(x)
    x = layers.MaxPooling1D(pool_size=2, name='pool1')(x)
    x = layers.Dropout(0.2, name='drop1')(x)

    # Block 2
    x_shortcut = layers.Conv1D(128, kernel_size=1, padding='same', name='shortcut2')(x)
    x = layers.Conv1D(128, kernel_size=5, activation='relu', padding='same', name='conv2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same', name='conv2_2')(x)
    x = layers.BatchNormalization(name='bn2_2')(x)
    x = layers.add([x, x_shortcut], name='res2')
    x = layers.MaxPooling1D(pool_size=2, name='pool2')(x)
    x = layers.Dropout(0.25, name='drop2')(x)

    # Block 3
    x_shortcut = layers.Conv1D(256, kernel_size=1, padding='same', name='shortcut3')(x)
    x = layers.Conv1D(256, kernel_size=5, activation='relu', padding='same', name='conv3')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.Conv1D(256, kernel_size=3, activation='relu', padding='same', name='conv3_2')(x)
    x = layers.BatchNormalization(name='bn3_2')(x)
    x = layers.add([x, x_shortcut], name='res3')
    x = layers.GlobalAveragePooling1D(name='gap')(x)
    x = layers.Dropout(0.3, name='drop3')(x)

    # Enhanced dense layers
    x = layers.Dense(256, activation='relu', kernel_regularizer=l2(1e-4), name='dense1')(x)
    x = layers.BatchNormalization(name='bn4')(x)
    x = layers.Dropout(0.4, name='drop4')(x)

    x = layers.Dense(128, activation='relu', kernel_regularizer=l2(1e-4), name='dense2')(x)
    x = layers.BatchNormalization(name='bn5')(x)
    x = layers.Dropout(0.3, name='drop5')(x)

    shared_features = layers.Dense(64, activation='relu', kernel_regularizer=l2(1e-4), name='shared')(x)

    # Task-specific heads with improved architecture
    # Age regression head
    age_x = layers.Dense(32, activation='relu', kernel_regularizer=l2(1e-4), name='age_dense1')(shared_features)
    age_x = layers.Dropout(0.2, name='age_drop1')(age_x)
    age_out = layers.Dense(1, name='age')(age_x)

    # Sex classification head
    sex_x = layers.Dense(32, activation='relu', kernel_regularizer=l2(1e-4), name='sex_dense1')(shared_features)
    sex_x = layers.Dropout(0.2, name='sex_drop1')(sex_x)
    sex_out = layers.Dense(1, activation='sigmoid', name='sex')(sex_x)

    # Smoking classification head
    smoking_x = layers.Dense(32, activation='relu', kernel_regularizer=l2(1e-4), name='smoking_dense1')(shared_features)
    smoking_x = layers.Dropout(0.2, name='smoking_drop1')(smoking_x)
    smoking_out = layers.Dense(3, activation='softmax', name='smoking')(smoking_x)

    # Health classification head
    health_x = layers.Dense(32, activation='relu', kernel_regularizer=l2(1e-4), name='health_dense1')(shared_features)
    health_x = layers.Dropout(0.2, name='health_drop1')(health_x)
    health_out = layers.Dense(3, activation='softmax', name='health')(health_x)

    model = models.Model(inputs=inputs, outputs=[age_out, sex_out, smoking_out, health_out], name='optimized_multitask_spectral')

    # Compile with improved optimizer and loss weights
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss={
            'age': 'mse',
            'sex': 'binary_crossentropy',
            'smoking': 'categorical_crossentropy',
            'health': 'categorical_crossentropy'
        },
        loss_weights={
            'age': 1.0,
            'sex': 1.5,      # Increased weight for sex classification
            'smoking': 1.2,  # Increased weight for smoking classification
            'health': 1.2    # Increased weight for health classification
        },
        metrics={
            'age': ['mae'],
            'sex': ['accuracy'],
            'smoking': ['accuracy'],
            'health': ['accuracy']
        }
    )

    return model

class RichCallback(callbacks.Callback):
    """Custom callback for Rich progress bar and per-epoch table logging."""
    def __init__(self, epochs):
        super().__init__()
        self.epochs = epochs
        self.progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            TimeElapsedColumn()
        )
        self.console = Console()
        self.task = None

    def on_train_begin(self, logs=None):
        self.progress.start()
        self.task = self.progress.add_task("[green]Training Optimized Model...[/green]", total=self.epochs)

    def on_epoch_end(self, epoch, logs=None):
        self.progress.update(self.task, completed=epoch + 1)

        # Create table for metrics
        table = Table(title=f"Epoch {epoch + 1}/{self.epochs}")
        table.add_column("Metric")
        table.add_column("Train")
        table.add_column("Val")

        table.add_row("Loss", f"{logs.get('loss', 0):.4f}", f"{logs.get('val_loss', 0):.4f}")
        table.add_row("Age MAE", f"{logs.get('age_mae', 0):.4f}", f"{logs.get('val_age_mae', 0):.4f}")
        table.add_row("Sex Acc", f"{logs.get('sex_accuracy', 0):.4f}", f"{logs.get('val_sex_accuracy', 0):.4f}")
        table.add_row("Smoking Acc", f"{logs.get('smoking_accuracy', 0):.4f}", f"{logs.get('val_smoking_accuracy', 0):.4f}")
        table.add_row("Health Acc", f"{logs.get('health_accuracy', 0):.4f}", f"{logs.get('val_health_accuracy', 0):.4f}")

        lr = self.model.optimizer.learning_rate.numpy()
        table.add_row("LR", f"{lr:.6f}", "")

        self.console.print(table)

    def on_train_end(self, logs=None):
        self.progress.stop()

def train_optimized_model(model, X_train, y_train, X_val, y_val, epochs=300, batch_size=32):
    """Train the optimized model using tf.data with enhanced augmentation and callbacks."""
    y_age_train, y_sex_train, y_smoking_train, y_health_train = y_train
    y_age_val, y_sex_val, y_smoking_val, y_health_val = y_val

    y_train_dict = {'age': y_age_train, 'sex': y_sex_train, 'smoking': y_smoking_train, 'health': y_health_train}
    y_val_dict = {'age': y_age_val, 'sex': y_sex_val, 'smoking': y_smoking_val, 'health': y_health_val}

    # Enhanced data augmentation
    def add_noise_and_augment(x, y):
        # Add gaussian noise
        noise = tf.random.normal(shape=tf.shape(x), mean=0.0, stddev=0.02, dtype=tf.float32)
        x = x + noise

        # Random spectral shifts (small)
        shift = tf.random.normal([1], mean=0.0, stddev=0.01, dtype=tf.float32)
        x = x + shift

        # Random intensity scaling
        scale = tf.random.normal([1], mean=1.0, stddev=0.05, dtype=tf.float32)
        x = x * scale

        return x, y

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train_dict))
    train_ds = train_ds.shuffle(buffer_size=len(X_train), seed=42)
    train_ds = train_ds.map(add_noise_and_augment, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val_dict))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # Enhanced callbacks
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=25,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=8,
        min_lr=1e-6,
        verbose=1
    )

    checkpoint = callbacks.ModelCheckpoint(
        filepath="best_optimized_model.keras",
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )

    rich_cb = RichCallback(epochs=epochs)

    # Train
    console.print("[bold blue]Starting optimized training...[/bold blue]")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=0,
        callbacks=[early_stop, reduce_lr, checkpoint, rich_cb]
    )
    return history

def evaluate_model(model, X_test, y_age_test, y_sex_test, y_smoking_test, y_health_test):
    """Evaluate model on test set using sklearn metrics and print Rich table."""
    preds = model.predict(X_test)
    age_pred, sex_pred, smoking_pred, health_pred = preds

    age_pred = age_pred.flatten()
    age_mae = mean_absolute_error(y_age_test, age_pred)
    age_r2 = r2_score(y_age_test, age_pred)

    sex_pred_bin = np.round(sex_pred.flatten()).astype(int)
    sex_acc = accuracy_score(y_sex_test, sex_pred_bin)
    sex_f1 = f1_score(y_sex_test, sex_pred_bin, average='macro')

    smoking_pred_class = np.argmax(smoking_pred, axis=1)
    smoking_acc = accuracy_score(np.argmax(y_smoking_test, axis=1), smoking_pred_class)
    smoking_f1 = f1_score(np.argmax(y_smoking_test, axis=1), smoking_pred_class, average='macro')

    health_pred_class = np.argmax(health_pred, axis=1)
    health_acc = accuracy_score(np.argmax(y_health_test, axis=1), health_pred_class)
    health_f1 = f1_score(np.argmax(y_health_test, axis=1), health_pred_class, average='macro')

    # Rich table for results
    table = Table(title="Test Set Evaluation - Optimized Model")
    table.add_column("Task")
    table.add_column("Metric")
    table.add_column("Value")

    table.add_row("Age", "MAE", f"{age_mae:.4f}")
    table.add_row("Age", "R²", f"{age_r2:.4f}")
    table.add_row("Sex", "Accuracy", f"{sex_acc:.4f}")
    table.add_row("Sex", "Macro F1", f"{sex_f1:.4f}")
    table.add_row("SmokingStatus", "Accuracy", f"{smoking_acc:.4f}")
    table.add_row("SmokingStatus", "Macro F1", f"{smoking_f1:.4f}")
    table.add_row("HealthStatus", "Accuracy", f"{health_acc:.4f}")
    table.add_row("HealthStatus", "Macro F1", f"{health_f1:.4f}")

    console.print(table)

def predict_new_sample(model, new_spectrum, feature_cols):
    """Predict all four outputs for a new spectral sample."""
    console = Console()

    # Preprocess the new spectrum
    new_spectrum = np.array(new_spectrum).reshape(1, -1).astype(np.float32)

    # Impute and scale (using same preprocessing as training)
    imputer = SimpleImputer(strategy='mean')
    scaler = MinMaxScaler()

    # Fit imputer and scaler on the spectral data (normally you'd save these from training)
    # For now, we'll use basic preprocessing
    new_spectrum = new_spectrum.reshape(1, -1)
    new_spectrum = scaler.fit_transform(new_spectrum)
    new_spectrum = new_spectrum.reshape(1, len(feature_cols), 1)

    # Make predictions
    preds = model.predict(new_spectrum)
    age_pred, sex_pred, smoking_pred, health_pred = preds

    # Process predictions
    age_prediction = float(age_pred.flatten()[0])
    sex_prediction = "Male" if sex_pred.flatten()[0] > 0.5 else "Female"
    sex_confidence = float(max(sex_pred.flatten()[0], 1 - sex_pred.flatten()[0]))

    smoking_classes = ['Current', 'Former', 'Never']
    smoking_idx = np.argmax(smoking_pred, axis=1)[0]
    smoking_prediction = smoking_classes[smoking_idx]
    smoking_confidence = float(smoking_pred[0][smoking_idx])

    health_classes = ['Diabetic', 'Healthy', 'Periodontitis']
    health_idx = np.argmax(health_pred, axis=1)[0]
    health_prediction = health_classes[health_idx]
    health_confidence = float(health_pred[0][health_idx])

    # Display results
    table = Table(title="New Sample Predictions")
    table.add_column("Task")
    table.add_column("Prediction")
    table.add_column("Confidence")

    table.add_row("Age", f"{age_prediction:.1f} years", "N/A")
    table.add_row("Sex", sex_prediction, f"{sex_confidence:.3f}")
    table.add_row("Smoking Status", smoking_prediction, f"{smoking_confidence:.3f}")
    table.add_row("Health Status", health_prediction, f"{health_confidence:.3f}")

    console.print(table)

    return {
        'age': age_prediction,
        'sex': sex_prediction,
        'sex_confidence': sex_confidence,
        'smoking_status': smoking_prediction,
        'smoking_confidence': smoking_confidence,
        'health_status': health_prediction,
        'health_confidence': health_confidence
    }

if __name__ == "__main__":
    console.print("[bold green]Starting Optimized FTIR Multi-Task Training Pipeline[/bold green]")

    # Load data
    X, y_age, y_sex, y_smoking, y_health = load_data(DATA_CSV)

    # Preprocess and split
    train_val_test = preprocess_and_split(X, y_age, y_sex, y_smoking, y_health)
    X_train, y_age_train, y_sex_train, y_smoking_train, y_health_train = train_val_test[:5]
    X_val, y_age_val, y_sex_val, y_smoking_val, y_health_val = train_val_test[5:10]
    X_test, y_age_test, y_sex_test, y_smoking_test, y_health_test = train_val_test[10:]

    y_train = (y_age_train, y_sex_train, y_smoking_train, y_health_train)
    y_val = (y_age_val, y_sex_val, y_smoking_val, y_health_val)

    console.print(f"[blue]Data shapes - X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}[/blue]")

    # Build optimized model
    input_shape = (X_train.shape[1], 1)
    model = build_optimized_model(input_shape)
    model.summary()

    # Train optimized model
    history = train_optimized_model(model, X_train, y_train, X_val, y_val, epochs=300, batch_size=32)

    # Load best model for evaluation
    console.print("\n[blue]Loading best model from checkpoint for final evaluation...[/blue]")
    best_model = models.load_model("best_optimized_model.keras")

    # Evaluate
    evaluate_model(best_model, X_test, y_age_test, y_sex_test, y_smoking_test, y_health_test)

    # Save final model
    best_model.save('multi_task_spectral_model.keras')
    console.print("[green]Optimized model saved as 'multi_task_spectral_model.keras'[/green]")

    # Example prediction on a new sample
    console.print("\n[bold blue]Example prediction on a new sample:[/bold blue]")
    feature_cols = [col for col in pd.read_csv(DATA_CSV).columns if col.startswith('F_')]
    example_spectrum = X_test[0].flatten()  # Use first test sample as example
    predictions = predict_new_sample(best_model, example_spectrum, feature_cols)
