import streamlit as st
import tensorflow as tf
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


st.set_page_config(
    page_title="NLP Chatbot",
    page_icon="🤖"
)

st.title("🤖 NLP Chatbot")
st.write("A simple RNN chatbot built with TensorFlow and deployed on Azure.")



train_texts = [
    "hello",
    "hi",
    "hey",
    "what is your name",
    "who are you",
    "bye",
    "goodbye",
    "thanks",
    "thank you"
]

train_labels = [
    "greet",
    "greet",
    "greet",
    "identity",
    "identity",
    "bye",
    "bye",
    "thanks",
    "thanks"
]


responses = {
    "greet": "Hello! How can I help you?",
    "identity": "I am an NLP chatbot prototype built using an RNN model.",
    "bye": "Goodbye! See you next time.",
    "thanks": "You're welcome!"
}



label_to_id = {
    label: i
    for i, label in enumerate(sorted(set(train_labels)))
}

id_to_label = {
    i: label
    for label, i in label_to_id.items()
}

y = np.array([
    label_to_id[label]
    for label in train_labels
])


tokenizer = Tokenizer(
    num_words=2000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(train_texts)

sequences = tokenizer.texts_to_sequences(train_texts)

X = pad_sequences(
    sequences,
    maxlen=6,
    padding="post"
)




@st.cache_resource
def create_model():

    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(
            input_dim=2000,
            output_dim=16
        ),

        tf.keras.layers.SimpleRNN(
            32,
            activation="tanh"
        ),

        tf.keras.layers.Dense(
            len(label_to_id),
            activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X,
        y,
        epochs=50,
        verbose=0
    )

    return model


model = create_model()




def bot_reply(text):

    sequence = tokenizer.texts_to_sequences([text])

    sequence = pad_sequences(
        sequence,
        maxlen=6,
        padding="post"
    )

    probabilities = model.predict(
        sequence,
        verbose=0
    )[0]

    predicted_id = int(
        np.argmax(probabilities)
    )

    intent = id_to_label[predicted_id]

    return responses[intent]




if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 Try saying hi to me."
        }
    ]


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])




user_message = st.chat_input(
    "Type your message..."
)


if user_message:

    # Show user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_message
    })

    with st.chat_message("user"):
        st.write(user_message)


    # Generate bot response
    response = bot_reply(user_message)


    # Show chatbot response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    with st.chat_message("assistant"):
        st.write(response)