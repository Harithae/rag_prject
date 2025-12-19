import axios from "axios";
import { useState } from "react";

function App() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [source, setSource] = useState("");

  const ask = async () => {
    const res = await axios.post("http://localhost:8000/ask", {
      query: question
    });
    setAnswer(res.data.answer);
    setSource(res.data.source);
  };

  return (
    <div style={{ padding: 20 }}>
      <h1>Manufacturing Compliance RAG</h1>
      <input
        style={{ width: "60%", padding: 8 }}
        value={question}
        onChange={e => setQuestion(e.target.value)}
      />
      <button onClick={ask}>Ask</button>
      <pre style={{ marginTop: 20 }}>{answer}</pre>
      <pre style={{ marginBottom: 20 }}>{source}</pre>
    </div>
  );
}

export default App;
