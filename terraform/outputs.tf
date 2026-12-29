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

output "ssh_command" {
  description = "Commande SSH pour se connecter a la VM"
  value       = "ssh ubuntu@${oci_core_instance.olivesmart_vm.public_ip}"
}
