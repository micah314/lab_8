"""
Transformer network for text generation.
Author:
Date:
"""
import tensorflow as tf
from pathlib import Path
import numpy as np

def main():
    url = "https://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip"
    path = tf.keras.utils.get_file("spa-eng.zip", origin=url, cache_dir="datasets", extract=True)
    text = (Path(path).with_name("spa-eng") / "spa.txt").read_text()
    print(text)
    text = text.replace("¡", "").replace("¿", "")
    pairs = [line.split("\t") for line in text.splitlines()]
    np.random.shuffle(pairs)
    sentences_en, sentences_es = zip(*pairs) 

    #text vectorization layers
    vocab_size = 1000
    max_length = 50
    text_vec_layer_en = tf.keras.layers.TextVectorization(
    vocab_size, output_sequence_length=max_length)
    text_vec_layer_es = tf.keras.layers.TextVectorization(
     vocab_size, output_sequence_length=max_length)
    text_vec_layer_en.adapt(sentences_en)
    text_vec_layer_es.adapt([f"startofseq {s} endofseq" for s in sentences_es])

    #splitting training and validation
    X_train = tf.constant(sentences_en[:100_000])
    X_valid = tf.constant(sentences_en[100_000:])
    X_train_dec = tf.constant([f"startofseq {s}" for s in sentences_es[:100_000]])
    X_valid_dec = tf.constant([f"startofseq {s}" for s in sentences_es[100_000:]])
    Y_train = text_vec_layer_es([f"{s} endofseq" for s in sentences_es[:100_000]])
    Y_valid = text_vec_layer_es([f"{s} endofseq" for s in sentences_es[100_000:]])

    encoder_inputs = tf.keras.layers.Input(shape=[], dtype=tf.string)
    decoder_inputs = tf.keras.layers.Input(shape=[], dtype=tf.string)

    embed_size = 128
    encoder_input_ids = text_vec_layer_en(encoder_inputs)
    decoder_input_ids = text_vec_layer_es(decoder_inputs)
    encoder_embedding_layer = tf.keras.layers.Embedding(vocab_size, embed_size,
    mask_zero=True)
    decoder_embedding_layer = tf.keras.layers.Embedding(vocab_size, embed_size,
    mask_zero=True)
    encoder_embeddings = encoder_embedding_layer(encoder_input_ids)
    decoder_embeddings = decoder_embedding_layer(decoder_input_ids)

    encoder = tf.keras.layers.LSTM(512, return_state=True)
    encoder_outputs, *encoder_state = encoder(encoder_embeddings)

    decoder = tf.keras.layers.LSTM(512, return_sequences=True)
    decoder_outputs = decoder(decoder_embeddings, initial_state=encoder_state)

    output_layer = tf.keras.layers.Dense(vocab_size, activation="softmax")

    Y_proba = output_layer(decoder_outputs)

    model = tf.keras.Model(inputs=[encoder_inputs, decoder_inputs],
    outputs=[Y_proba])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="nadam",
    metrics=["accuracy"])
    model.fit((X_train, X_train_dec), Y_train, epochs=10,
    validation_data=((X_valid, X_valid_dec), Y_valid))


    max_length = 50 # max length in the whole training set
    embed_size = 128
    pos_embed_layer = tf.keras.layers.Embedding(max_length, embed_size)
    batch_max_len_enc = tf.shape(encoder_embeddings)[1]
    encoder_in = encoder_embeddings + pos_embed_layer(tf.range(batch_max_len_enc))
    batch_max_len_dec = tf.shape(decoder_embeddings)[1]
    decoder_in = decoder_embeddings + pos_embed_layer(tf.range(batch_max_len_dec))
  
    pos_embed_layer = PositionalEncoding(max_length, embed_size)
    encoder_in = pos_embed_layer(encoder_embeddings)
    decoder_in = pos_embed_layer(decoder_embeddings)    

    translate('i like soccer', max_length, model, text_vec_layer_es)

class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, max_length, embed_size, dtype=tf.float32, **kwargs):
        super().__init__(dtype=dtype, **kwargs)
        assert embed_size % 2 == 0, "embed_size must be even"
        p, i = np.meshgrid(np.arange(max_length),
        2 * np.arange(embed_size // 2))
        pos_emb = np.empty((1, max_length, embed_size))
        pos_emb[0, :, ::2] = np.sin(p / 10_000 ** (i / embed_size)).T
        pos_emb[0, :, 1::2] = np.cos(p / 10_000 ** (i / embed_size)).T
        self.pos_encodings = tf.constant(pos_emb.astype(self.dtype))
        self.supports_masking = True
    def call(self, inputs):
        batch_max_length = tf.shape(inputs)[1]
        return inputs + self.pos_encodings[:, :batch_max_length]
    
def translate(sentence_en, max_length, model, text_vec_layer_es):
 translation = ""
 for word_idx in range(max_length):
    X = np.array([sentence_en]) # encoder input
    X_dec = np.array(["startofseq " + translation]) # decoder input
    y_proba = model.predict((X, X_dec))[0, word_idx] # last token's probas
    predicted_word_id = np.argmax(y_proba)
    predicted_word = text_vec_layer_es.get_vocabulary()[predicted_word_id]
    if predicted_word == "endofseq":
        break
    translation += " " + predicted_word
 return translation.strip()

main()
