output "public_ip" {
  description = "Adresse IP publique de la VM Oracle Cloud"
  value       = oci_core_instance.olivesmart_vm.public_ip
}

output "frontend_url" {
  description = "URL de l'interface OliveSmart (protegee par login)"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:3000"
}

output "grafana_url" {
  description = "URL du dashboard Grafana"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:3001"
}

output "prometheus_url" {
  description = "URL de Prometheus"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:9090"
}

output "springboot_gateway_url" {
  description = "URL de la passerelle Spring Boot"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:8080"
}

output "ai_engine_url" {
  description = "URL HTTP du moteur IA Python"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:8000"
}

output "rabbitmq_management_url" {
  description = "URL de la console d'administration RabbitMQ"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:15672"
}

output "loki_url" {
  description = "URL de Loki"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:3100"
}

output "promtail_url" {
  description = "URL de Promtail"
  value       = "http://${oci_core_instance.olivesmart_vm.public_ip}:9080"
}

output "ssh_command" {
  description = "Commande SSH pour se connecter a la VM"
  value       = "ssh ubuntu@${oci_core_instance.olivesmart_vm.public_ip}"
}
