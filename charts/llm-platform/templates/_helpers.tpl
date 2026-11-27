{{- define "llm-platform.labels" -}}
app.kubernetes.io/part-of: llm-platform
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end }}

{{- define "llm-platform.operatorName" -}}
{{ .Release.Name }}-operator
{{- end }}
